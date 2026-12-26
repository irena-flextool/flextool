"""``lifetime_technical``, ``payback_time``, ``net_salvage_value`` and ``no_reinvestment`` end to end (data version 81).

* A database with the version-80 names (``lifetime``, ``salvage_value``, ``no_investment``), migrated, is the same
  database as the one written with the new names (so every scenario builds the same LP).
* ``payback_time`` sets the annuity factor and nothing else: with the same technical lifetime (so the same
  window), the objective coefficient of every investment variable scales by the ratio of the annuity factors.
* Without ``payback_time`` the payback time is the technical lifetime: ``lifetime_technical`` L alone builds the
  LP of L and ``payback_time`` L, in a single and a stochastic solve (a rolling solve does not invest).

Fixtures are built from JSON: ``tests.json`` and ``stoch_two_period_invest.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from spinedb_api import from_database

from tests.db_utils import as_node_storage_data
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import FLEXTOOL_ROOT, PLANT, RunCache, b64, build
from tests.engine.test_user_constraint_capacity_terms import CHAIN, SINGLE, STOCH_CHAIN, STOCH_JSON
from flextool.update_flextool.db_handle import open_database_mapping

TESTS_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "tests.json"
NEW_TO_OLD = {"lifetime_technical": "lifetime", "net_salvage_value": "salvage_value"}

_RUNS = RunCache()


def _as_version_80(data: dict) -> dict:
    """``data`` (a fixture JSON at version 81) written with the version-80 names: ``lifetime_technical`` is
    ``lifetime`` and ``net_salvage_value`` is ``salvage_value`` (definitions, types and values), ``payback_time`` is
    dropped (definition and types: the migration has to make it; ``data`` has no ``payback_time`` value), the
    ``lifetime_methods`` member and the values ``no_reinvestment`` are ``no_investment``, the storages are storage
    nodes again (the vocabulary before version 85, ``db_utils.as_node_storage_data``), and the version is 80."""
    old = as_node_storage_data(data)
    new_member, old_member = b64("no_reinvestment"), b64("no_investment")
    old["parameter_definitions"] = [[r[0], NEW_TO_OLD.get(r[1], r[1]), *r[2:]] for r in old["parameter_definitions"]
                                    if r[1] != "payback_time"]
    for r in old["parameter_definitions"]:
        if r[:2] == ["model", "version"]:
            r[2] = b64(80, "float")
    old["parameter_types"] = [[r[0], NEW_TO_OLD.get(r[1], r[1]), *r[2:]] for r in old["parameter_types"]
                              if r[1] != "payback_time"]
    old["parameter_value_lists"] = [[r[0], old_member] if r[0] == "lifetime_methods" and r[1] == new_member else r
                                    for r in old["parameter_value_lists"]]
    assert not [r for r in old["parameter_values"] if r[2] == "payback_time"]
    values = []
    for r in old["parameter_values"]:
        r = [r[0], r[1], NEW_TO_OLD.get(r[2], r[2]), r[3], *r[4:]]
        if r[2] == "lifetime_method" and r[3] == new_member:
            r[3] = old_member
        values.append(r)
    old["parameter_values"] = values
    return old


def database_content(url: str) -> dict:
    """The definitions, list members, entities, scenarios and stored values (their bytes) of *url*: all that a model is
    built from (not the markers of an upgrade, which only make notices)."""
    with open_database_mapping(url) as db:
        return {
            "defs": {(d["entity_class_name"], d["name"]): (d["description"], tuple(d["parameter_type_list"] or ()),
                                                           d["parameter_group_name"], d["parameter_value_list_name"],
                                                           from_database(d["default_value"], d["default_type"]))
                     for d in db.get_items("parameter_definition")},
            "lists": sorted((x["parameter_value_list_name"], x["index"], x["parsed_value"])
                            for x in db.get_items("list_value")),
            "entities": {(e["entity_class_name"], tuple(e["entity_byname"])) for e in db.get_items("entity")},
            "activity": {(e["entity_class_name"], tuple(e["entity_byname"]), e["alternative_name"]): e["active"]
                         for e in db.get_items("entity_alternative")},
            "classes": {c["name"]: c["active_by_default"] for c in db.get_items("entity_class")},
            "scenarios": {(s["scenario_name"], s["alternative_name"]): s["rank"]
                          for s in db.get_items("scenario_alternative")},
            "values": {(v["entity_class_name"], tuple(v["entity_byname"]), v["parameter_definition_name"],
                        v["alternative_name"]): (bytes(v["value"]), v["type"])
                       for v in db.get_items("parameter_value")},
        }


def with_former_shares(content: dict) -> dict:
    """The :func:`database_content` *content* of ``tests.json`` with what the upgrade to data version 90 adds.  Each of its
    four reserve links has its ``max_share`` in the alternative ``reserve`` or ``reserve_n_1`` only, and is in the model
    wherever its unit and ``west`` are.  So a scenario with the unit and without that alternative read no share, no
    reserve: the upgrade writes 0 in ``init``, the lowest alternative of all those scenarios."""
    links = [(reserve, "up", unit, "west") for reserve in ("n_1", "primary") for unit in ("coal_plant", "wind_plant")]
    zeros = {("reserve__upDown__unit__node", link, "max_share", "init"): (b"0.0", "float") for link in links}
    assert not zeros.keys() & content["values"].keys()
    return {**content, "values": {**content["values"], **zeros}}


def test_a_version_80_database_migrates_to_the_same_database(tmp_path) -> None:
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db, without_built_in_storages

    data = json.loads(TESTS_JSON.read_text(encoding="utf-8"))
    (tmp_path / "old.json").write_text(json.dumps(_as_version_80(data)), encoding="utf-8")
    old_url = json_to_db(tmp_path / "old.json", tmp_path / "old.sqlite")
    with open_database_mapping(old_url) as db:
        assert db.get_items("parameter_definition", entity_class_name="unit", name="lifetime")
        assert not db.get_items("parameter_definition", entity_class_name="unit", name="payback_time")
    migrate_database(old_url)
    # The built-in storages cannot be in a version 80 database (the helper leaves them out): compare without them.
    (tmp_path / "new.json").write_text(json.dumps(without_built_in_storages(data)), encoding="utf-8")
    new_url = json_to_db(tmp_path / "new.json", tmp_path / "new.sqlite")
    migrated, direct = database_content(old_url), with_former_shares(database_content(new_url))
    assert any(k[2] == "lifetime_technical" for k in migrated["values"])
    assert not any(k[2] == "payback_time" for k in migrated["values"])
    for part in direct:
        assert migrated[part] == direct[part], part


# ---------------------------------------------------------------------------
# payback_time sets the annuity factor
#
# coal_plant invests (invest_no_limit) with invest_cost I = 1000 CUR/kW, discount_rate r = 0.05, fixed_cost 0 and
# lifetime_technical L = 20 (the window: every period of the run), payback_time n = 10 or 20; the model's
# social_discount_rate is ρ = 0.04 (alternative invest_solveSequence_5weeks), discount_offset_investment 0.  The plant
# pays a level yearly price for each year in service (docs/how_to/investment.md "One level price for each year of
# service"): the loan A = I / ä(n, r), paid at year starts over n years, sized to be worth I at r; its present value
# at ρ, A · ä(n, ρ), spread evenly over the L years: p(n) = I · ä(n, ρ) / (ä(n, r) · ä(L, ρ)), with the annuity-due
# factor ä(n, i) = (1 − (1 + i)^−n) · (1 + i) / i.  The objective coefficient of v_invest[coal_plant, d] is
# p(n) · 1000 · (the discounting of the window, the same for both n) · unitsize, so the 10-year coefficient over the
# 20-year one is
#   [ä(10, ρ) / ä(10, r)] / [ä(20, ρ) / ä(20, r)]
#     ä(10, 0.04) = 0.3244358 · 26 = 8.4353316,   ä(10, 0.05) = 0.3860867 · 21 = 8.1078217,
#     ä(20, 0.04) = 0.5436131 · 26 = 14.1339394,  ä(20, 0.05) = 0.6231105 · 21 = 13.0853209,
#   ratio 1.0403945 / 1.0801366 = 0.9632059 (r above ρ: the shorter payback time is cheaper).


def _annuity_due(n: float, i: float) -> float:
    return (1.0 - (1.0 + i) ** -n) * (1.0 + i) / i


def _level_price_ratio(r: float, rho: float, n: float, n_ref: float) -> float:
    """p(n) / p(n_ref) of the level yearly price; the lifetime factor ä(L, ρ) cancels."""
    return (_annuity_due(n, rho) / _annuity_due(n, r)) / (_annuity_due(n_ref, rho) / _annuity_due(n_ref, r))


def _invest_objective(tmp_path_factory, chain: list[str], payback: float) -> dict[str, dict[str, float]]:
    """``{solve: {v_invest column of coal_plant: objective coefficient}}`` (unscaled build)."""
    values = [["unit", PLANT, name, b64(v, "float")] for name, v in (
        ("invest_cost", 1000.0), ("discount_rate", 0.05), ("fixed_cost", 0.0), ("lifetime_technical", 20.0),
        ("payback_time", payback))] + [["unit", PLANT, "invest_method", b64("invest_no_limit", "str")],
                                       # the lifetime_method default before data version 86
                                       ["unit", PLANT, "lifetime_method", b64("reinvest_automatic", "str")]]
    steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"payback_{len(chain)}_{int(payback)}", values=values,
                            base_chain=chain)
    out = {}
    for name, step in steps.items():
        m = build(step.flex_data).canonicalise()
        out[name] = {m.col_names[c]: float(m.col_obj[c]) for c in range(m.n_cols)
                     if m.col_names[c].startswith("v_invest") and f"{PLANT}," in m.col_names[c]}
    return out


@pytest.mark.solver
@pytest.mark.parametrize("chain", [SINGLE, CHAIN], ids=["single", "chain"])
def test_payback_time_sets_the_annuity_factor(tmp_path_factory, chain) -> None:
    ten = _invest_objective(tmp_path_factory, chain, 10.0)
    twenty = _invest_objective(tmp_path_factory, chain, 20.0)
    ratio = _level_price_ratio(0.05, 0.04, 10.0, 20.0)
    assert ratio == pytest.approx(0.9632059, rel=1e-7)
    assert list(ten) == list(twenty)
    checked = 0
    for solve, cols in twenty.items():
        assert set(ten[solve]) == set(cols), solve
        for col, coef in cols.items():
            assert coef != 0.0, (solve, col)
            assert ten[solve][col] == pytest.approx(ratio * coef, rel=1e-9), (solve, col)
            checked += 1
    assert checked >= 4


# ---------------------------------------------------------------------------
# No payback_time: the payback time is the technical lifetime


def _has_payback(fixture: Path, entity: str) -> bool:
    """Whether ``fixture`` has a ``payback_time`` value of ``entity`` (in any alternative)."""
    data = json.loads(fixture.read_text(encoding="utf-8"))
    return any(r[1] == entity and r[2] == "payback_time" for r in data["parameter_values"])


CASES = {
    # case: (entity, fixture, base chain, extra values, technical lifetime)
    "single": (PLANT, TESTS_JSON, SINGLE,
               [["unit", PLANT, "lifetime_method", b64("reinvest_choice", "str")],
                ["unit", PLANT, "invest_method", b64("invest_retire_no_limit", "str")],
                ["unit", PLANT, "net_salvage_value", b64(50.0, "float")]], 10.0),
    "stochastic": ("peaker", STOCH_JSON, STOCH_CHAIN,
                   [["unit", "peaker", "lifetime_method", b64("reinvest_choice", "str")],
                    ["unit", "peaker", "invest_method", b64("invest_retire_no_limit", "str")],
                    ["unit", "peaker", "net_salvage_value", b64(0.1, "float")]], 1.0),
}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(CASES))
def test_technical_lifetime_alone_equals_both(tmp_path_factory, case) -> None:
    entity, fixture, chain, extra, life = CASES[case]
    assert not _has_payback(fixture, entity)
    runs = {}
    for with_payback in (False, True):
        values = list(extra) + [["unit", entity, "lifetime_technical", b64(life, "float")]]
        if with_payback:
            values.append(["unit", entity, "payback_time", b64(life, "float")])
        steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"alone_{case}_{with_payback}", values=values,
                                base_chain=chain, fixture_json=fixture)
        runs[with_payback] = steps
    alone, both = runs[False], runs[True]
    assert list(alone) == list(both) and both
    for name in both:
        assert lp_by_name(alone[name].flex_data) == lp_by_name(both[name].flex_data), name
