"""A built-in storage in its own unit of measure (data version 85, ST-4c): ``unit_of_measure`` and
``unit_conversion`` c [node unit per storage unit], the hand-derived cases of ``specs/release_4.8.0/st4/spec.md``
("ST-4c") and their twins.

The base is ST-3a's (``tests/model/test_round_trip_storage.py``): ``tests.json`` alternative ``init``, balance node
``elec`` (MWh), unit ``cheap`` (10 CUR/MWh) and unit ``peak`` (100 CUR/MWh, 200 MW), 1-h steps.  The storage ``S`` is a
hydrogen tank in kg on ``elec``: c = 1/30 MWh/kg (0.0333).

A built-in storage keeps its internal state node in elec's unit (D49): the amounts of the storage times c, its prices
per kg divided by c; the connection's efficiency stays sqrt(efficiency).
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache, b64_auto
from tests.model.test_round_trip_storage import R3_BASE, _base, _capacity, _flows, _obj, _value

_RUNS = RunCache()
C = 1.0 / 30.0
KG = dict(unit_of_measure="kg", unit_conversion=C)


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _storage(method: str, **parameters):
    entities = [["storage", "S", None], ["storage__node", ["S", "elec"], None]]
    raw = {"storage_method": method, "storage_start_end_method": "fix_start", "storage_state_start": 0.0, **parameters}
    values = [["storage", "S", k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items() if v is not None]
    return entities, values


def _run(tmp_path_factory, base, part, name: str):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1], base_chain=["init"],
                                  entities=base[0] + part[0])
    return list(steps.values())[-1]


# ── U2: round_trip ───────────────────────────────────────────────────────────────────────────────────────────────
#
# 2 steps; cheap in t1 only; elec [0, -1].  E 10 kg, F 1 kg/h, efficiency 0.81.  The state node holds 10 / 30 = 1/3 MWh, the connection is 1/30 MW.
# t1: charge 1 kg = 1/30 MWh into the tank, drawing (1/30) / 0.9 = 0.037037 MWh.  t2: discharge d with d / 0.9 <= 1/30:
# d = 0.03 MWh at elec.  Peak 1 - 0.03.

U1_BASE = dict(steps=2, inflow=[0.0, -1.0], cheap_avail=[1.0, 0.0])
U2 = dict(unit_size_energy=10.0, unit_size_flow=1.0, number_of_existing_storages=1.0, efficiency=0.81)


@pytest.mark.solver
def test_u2_round_trip_hydrogen_tank(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(**U1_BASE), _storage("round_trip_combined_limit", **U2, **KG), "u2")
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")] == pytest.approx([C, 0.0], abs=1e-9)
    assert flows[("S|flow", "S|state", "elec")] == pytest.approx([0.0, 0.03], abs=1e-9)
    assert flows[("peak", "peak", "elec")] == pytest.approx([0.0, 0.97], abs=1e-9)
    assert _value(step, "v_state", n="S|state")[0] * (10.0 * C) == pytest.approx(C, abs=1e-9)


#: The round_trip twin's storage values in kg and, by hand, in MWh (amounts × c, prices ÷ c); c = 0.25 MWh/kg.
C4 = 0.25
# lifetime_method reinvest_automatic: the default before data version 86, which these cases were written for.
TWIN_KG = dict(unit_size_energy=400.0, unit_size_flow=100.0, invest_cost_energy=4.0, invest_cost_flow=8.0,
               fixed_cost_energy=0.4, fixed_cost_flow=0.8, invest_max_total=200.0, other_operational_cost=2.0,
               penalty_down=40.0, inflow=0.4, efficiency=0.81, invest_method="invest_total",
               lifetime_technical=20.0, lifetime_method="reinvest_automatic", unit_of_measure="kg", unit_conversion=C4)
TWIN_MWH = dict(unit_size_energy=100.0, unit_size_flow=25.0, invest_cost_energy=16.0, invest_cost_flow=32.0,
                fixed_cost_energy=1.6, fixed_cost_flow=3.2, invest_max_total=50.0, other_operational_cost=8.0,
                penalty_down=160.0, inflow=0.1, efficiency=0.81, invest_method="invest_total",
                lifetime_technical=20.0, lifetime_method="reinvest_automatic")


@pytest.mark.solver
def test_u2_twin_round_trip_with_the_amounts_converted_by_hand(tmp_path_factory) -> None:
    """R3's load (8 steps; cheap in t1-t4; elec -10 in t5-t8; investment), the storage invested on its own energy and
    flow costs, with an invest limit, a variable cost, an inflow it may spill and fixed costs: in kg with c = 0.25
    the same LP solution as the storage in MWh with every amount × 0.25 and every price ÷ 0.25."""
    a = _run(tmp_path_factory, _base(**R3_BASE), _storage("round_trip_combined_limit", **TWIN_KG), "u2_kg")
    b = _run(tmp_path_factory, _base(**R3_BASE), _storage("round_trip_combined_limit", **TWIN_MWH), "u2_mwh")
    assert _obj(a) == pytest.approx(_obj(b), rel=1e-9)
    assert _capacity(a, "v_invest_n", "n", "S|state", 100.0) == pytest.approx(
        _capacity(b, "v_invest_n", "n", "S|state", 100.0), rel=1e-7)
    assert _capacity(a, "v_invest_p", "p", "S|flow", 25.0) == pytest.approx(
        _capacity(b, "v_invest_p", "p", "S|flow", 25.0), rel=1e-7)
    fa, fb = _flows(a), _flows(b)
    assert fa.keys() == fb.keys()
    for key in fa:
        assert fa[key] == pytest.approx(fb[key], abs=1e-7), key
    assert _value(a, "v_state", n="S|state") == pytest.approx(_value(b, "v_state", n="S|state"), abs=1e-7)
    assert _value(a, "vq_state_down", n="S|state") == pytest.approx(_value(b, "vq_state_down", n="S|state"), abs=1e-7)


# ── U3: guards ───────────────────────────────────────────────────────────────────────────────────────────────────


def _view(method: str = "round_trip_combined_limit", node_units=None, warn: bool = False, **params):
    from flextool.engine.input._storage_view import build_storage_view

    params = {"unit_size_energy": 10.0, **({"unit_size_flow": 1.0} if method != "node_is_the_storage" else {}),
              **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": method},
                              node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                              values=values, defaults={}, node_units=node_units or {}, warn=warn)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_unit_conversion_above_zero(value) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=r"storage S: unit_conversion must be above 0"):
        _view(unit_conversion=value)


def test_node_is_the_storage_takes_no_unit_conversion() -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="node_is_the_storage, which takes no unit_conversion"):
        _view("node_is_the_storage", unit_conversion=2.0)


def test_node_is_the_storage_unit_is_its_nodes() -> None:
    """D56: a unit_of_measure different from the node's is an error naming both; the same text is accepted."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match="storage S has unit_of_measure kg, but its node elec is in m3"):
        _view("node_is_the_storage", node_units={"elec": "m3"}, unit_of_measure="kg")
    with pytest.raises(FlexToolConfigError, match="storage S has unit_of_measure kg, but its node elec is in MWh"):
        _view("node_is_the_storage", unit_of_measure="kg")
    assert _view("node_is_the_storage", node_units={"elec": "kg"}, unit_of_measure="kg").node_of == {"S": "elec"}
    assert _view("node_is_the_storage", unit_of_measure="MWh").node_of == {"S": "elec"}


@pytest.mark.parametrize("method", ["round_trip_combined_limit", "discharge_only"])
def test_units_differ_without_a_conversion_warns(method) -> None:
    from tests._support.coded_warnings import capture_coded

    with capture_coded() as got:
        _view(method, warn=True, unit_of_measure="kg")
    assert "S" in got.names("W-0317")
    with capture_coded() as got:
        _view(method, warn=True, unit_of_measure="kg", unit_conversion=C)
        _view(method, warn=True, node_units={"elec": "kg"}, unit_of_measure="kg")
    assert not got.names("W-0317")


def test_round_trip_connection_takes_the_converted_size_and_prices() -> None:
    view = _view(unit_size_flow=4.0, invest_cost_flow=8.0, other_operational_cost=2.0, inflow=0.4,
                 penalty_up=40.0, unit_of_measure="kg", unit_conversion=C4)
    part = view.built_in["S"]
    conn = {name: v for _cls, _b, name, v in part.values}
    assert conn["virtual_unitsize"] == pytest.approx(1.0)
    assert conn["invest_cost"] == pytest.approx(32.0)
    assert conn["other_operational_cost"] == pytest.approx(8.0)
    assert part.node_values["inflow"] == pytest.approx(0.1)
    assert part.node_values["penalty_up"] == pytest.approx(160.0)
    assert part.state_conversion == C4


# ── Review fixes (D60) ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["round_trip_combined_limit", "discharge_only"])
def test_a_conversion_without_a_unit_of_measure_warns(method) -> None:
    """A unit_conversion other than 1 without unit_of_measure: the converted results would carry the node's label."""
    from tests._support.coded_warnings import capture_coded

    with capture_coded() as got:
        _view(method, warn=True, unit_conversion=1000.0)
    assert "S" in got.names("W-0317")
    with capture_coded() as got:
        _view(method, warn=True, unit_conversion=1.0)
    assert not got.names("W-0317")


@pytest.mark.parametrize("node_units, own, expected", [
    ({"elec": "m3"}, KG, "m3"),            # the state node is in the node's unit (D49)
    ({}, KG, None),                        # the node has no unit of its own: none written
    ({"elec": "m3"}, {}, "m3"),
])
def test_the_state_node_carries_its_unit(node_units, own, expected) -> None:
    part = _view(node_units=node_units, **own).built_in["S"]
    assert part.node_values.get("unit_of_measure") == expected


# Every storage parameter a round_trip storage in kg converts, as the engine reads it through both input routes:
# (engine class, its entity, engine parameter, the storage value 2, the value in the node's unit with c = 0.25).
# Amounts × c = 0.5, prices per kg ÷ c = 8; the discharge coefficient is at elec (MWh), unchanged.
_STATE, _FLOW = ("S|state",), ("S|flow",)
CONVERTED = {
    "unit_size_energy": ("node", _STATE, "virtual_unitsize", 0.5),
    "unit_size_flow": ("connection", _FLOW, "virtual_unitsize", 0.5),
    "inflow": ("node", _STATE, "inflow", 0.5),
    **{name: ("node", _STATE, name, 0.5) for name in (
        "invest_forced", "invest_max_period", "invest_max_total", "invest_min_period", "invest_min_total",
        "retire_max_period", "retire_max_total", "retire_min_period", "retire_min_total", "cumulative_max_capacity",
        "cumulative_min_capacity")},
    "invest_cost_energy": ("node", _STATE, "invest_cost", 8.0),
    "fixed_cost_energy": ("node", _STATE, "fixed_cost", 8.0),
    "invest_cost_flow": ("connection", _FLOW, "invest_cost", 8.0),
    "fixed_cost_flow": ("connection", _FLOW, "fixed_cost", 8.0),
    "other_operational_cost": ("connection", _FLOW, "other_operational_cost", 8.0),
    **{name: ("node", _STATE, name, 8.0) for name in (
        "life_extension_cost", "net_salvage_value", "penalty_up", "penalty_down", "storage_state_reference_price",
        "constraint_state_coeff")},
    **{f"constraint_energy{kind}_capacity_coeff": ("node", _STATE, f"constraint{kind}_capacity_coeff", 8.0)
       for kind in ("", "_cumulative_pre_built", "_in_construction", "_invested", "_retired")},
    "constraint_charge_coeff": ("connection__node", ("S|flow", "S|state"), "constraint_flow_coeff", 8.0),
    "constraint_discharge_coeff": ("connection__node", ("S|flow", "elec"), "constraint_flow_coeff", 2.0),
}
_COEFFS = {name for name in CONVERTED if name.startswith("constraint_")}


def _routes(tmp_path_factory, alt: str, parameters: dict) -> list[dict[tuple[str, tuple, str], list[float]]]:
    """``[{(class, entity, parameter): the numbers of its value}]`` the engine reads through the cascade reader and
    through the input derivation's proxy, for a round_trip storage S in kg (c = 0.25) on elec with *parameters*."""
    import spinedb_api as api

    from flextool.engine.input._spinedb_reader import SpineDbReader
    from flextool.engine.input._storage_view import _leaves
    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping
    from flextool.update_flextool.db_handle import open_database_mapping
    from tests.engine._unit_db import b64, make_db

    coeff = b64({"index_type": "str", "index_name": "constraint", "data": [["c1", 2.0]]}, "map")
    raw = {"unit_size_energy": 10.0, "unit_size_flow": 1.0, "unit_of_measure": "kg", "unit_conversion": C4,
           **parameters}
    entities, values = _storage("round_trip_combined_limit", **{k: (coeff if k in _COEFFS else v) for k, v in raw.items()})
    base = _base(**U1_BASE)
    url, scenario = make_db(tmp_path_factory, alt=alt, values=base[1] + values, base_chain=["init"],
                            entities=base[0] + entities + [["constraint", "c1", None]])
    wanted = {(cls, entity, name) for cls, entity, name, _v in CONVERTED.values()}
    reader = SpineDbReader(url, scenario=scenario)
    by_reader: dict = {}
    for cls, entity, name in wanted:
        frame = reader.parameter(cls, name)
        if frame.height == 0:
            continue
        columns = ["name"] if len(entity) == 1 else [c for c in frame.columns if c not in ("value",)][:2]
        rows = [r for r in frame.iter_rows(named=True) if tuple(str(r[c]) for c in columns) == entity]
        if rows:
            by_reader[(cls, entity, name)] = [float(r["value"]) for r in rows]
    by_proxy: dict = {}
    with open_database_mapping(url) as db:
        db.fetch_all("entity")
        db.fetch_all("parameter_value")
        api.filters.scenario_filter.scenario_filter_from_dict(
            db, api.filters.scenario_filter.scenario_filter_config(scenario))
        proxy = StorageViewMapping(db)
        for cls, entity, name in wanted:
            for pv in proxy.find_parameter_values(entity_class_name=cls, parameter_definition_name=name):
                if tuple(pv["entity_byname"]) == entity:
                    by_proxy[(cls, entity, name)] = _leaves(pv["parsed_value"])
    return [by_reader, by_proxy]


@pytest.mark.parametrize("group", ["amounts", "prices"])
def test_every_converted_parameter_in_both_routes(tmp_path_factory, group) -> None:
    """Each storage parameter of :data:`CONVERTED` given as 2 (in two databases: amounts, prices, so that no
    investment method has to fit them all) reads as its hand-converted value on S|state, S|flow or its arcs."""
    names = [n for n, (_c, _e, _p, v) in CONVERTED.items() if (v == 0.5) == (group == "amounts")
             and n not in ("unit_size_energy", "unit_size_flow")]
    if group == "amounts":
        names += ["unit_size_energy", "unit_size_flow"]
    given = {n: 2.0 for n in names}
    if group == "amounts":
        given.update(unit_size_energy=2.0, unit_size_flow=2.0)
    for route in _routes(tmp_path_factory, f"conv_{group}", given):
        for name in names:
            cls, entity, engine, expected = CONVERTED[name]
            assert route.get((cls, entity, engine)) == pytest.approx([expected]), name


def test_the_default_penalty_is_per_storage_unit(tmp_path_factory) -> None:
    """Without penalty_up / penalty_down the storage's default 10 000 CUR per kg is 40 000 CUR per MWh (c = 0.25),
    in both routes."""
    for route in _routes(tmp_path_factory, "conv_default_penalty", {"inflow": -1.0}):
        assert route.get(("node", _STATE, "penalty_up")) == pytest.approx([40000.0])


# ── G: a group's investment limit counts each storage in its own unit (D60) ─────────────────────────────────────
#
# R3's load (8 steps; cheap in t1-t4; elec -10 MW in t5-t8; no peak, so unserved energy costs the penalty).  S in kg,
# c = 0.25 MWh/kg, efficiency 0.81 (0.9 each way), invested with its energy (invest_cost_energy 1 CUR/kWh-of-kg; the
# flow follows the energy).  Alone S would invest 40 / 0.9 = 44.4 MWh = 177.8 kg.  Group G (invest_total) caps it at
# invest_max_total 80, in S's unit: 80 kg = 20 MWh (the state node is in MWh).


@pytest.mark.solver
def test_group_invest_limit_in_the_storage_unit(tmp_path_factory) -> None:
    from tests.engine._unit_db import b64_auto
    from tests.model.test_round_trip_storage import _capacity

    ents, vals = _storage("round_trip_combined_limit", unit_size_energy=400.0, unit_size_flow=100.0, efficiency=0.81,
                          invest_cost_energy=1.0, invest_method="invest_no_limit", lifetime_technical=20.0,
                          lifetime_method="reinvest_automatic",
                          unit_of_measure="kg", unit_conversion=C4)
    ents += [["group", "G", None], ["group__storage", ["G", "S"], None]]
    vals += [["group", "G", "invest_method", b64_auto("invest_total")],
             ["group", "G", "invest_max_total", b64_auto(80.0)]]
    step = _run(tmp_path_factory, _base(**R3_BASE), (ents, vals), "g_round_trip")
    # The state node's unit size is 400 kg = 100 MWh.
    assert _capacity(step, "v_invest_n", "n", "S|state", 400.0 * C4) / C4 == pytest.approx(80.0, rel=1e-6)
