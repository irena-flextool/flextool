"""A built-in storage's flow capacities in user constraints (``constraint_flow_capacity_coeff`` and the charge /
discharge versions, in service / invested / retired) and ``tie_energy_power_ratio_method`` (data version 85, ST-8,
``specs/release_4.8.0/st8/spec.md``): the hand-derived cases and their twins, the view's mapping and the notes.

The bases are ST-3a's R3 and ST-4's H3 (``tests/model/test_round_trip_storage.py``, ``test_separate_storage.py``):
node ``elec``, unit ``cheap`` (available where given), no ``peak`` unit (unserved energy costs the node's
penalty 10 000), one investment period, invest costs 1 per kW(h), unit sizes 100.  round_trip rte 0.81 (0.9 each
way); separate eta_c 0.8, eta_d 0.75.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache, b64
from tests.model.test_round_trip_storage import R3_BASE, _base, _capacity, _obj, _round_trip
from tests.model.test_round_trip_storage import _twin_parts as _rt_twin
from tests.model.test_separate_storage import _separate
from flextool.update_flextool.db_handle import open_database_mapping

_RUNS = RunCache()
# lifetime_method reinvest_automatic: the default before data version 86, which these cases were written for.
INVEST = dict(invest_method="invest_no_limit", lifetime_technical=20.0, lifetime_method="reinvest_automatic")


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _run(tmp_path_factory, base, part, name: str, extra: tuple[list, list] = ([], [])):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=base[1] + part[1] + extra[1],
                                  base_chain=["init"], entities=base[0] + part[0] + extra[0])
    return list(steps.values())[-1]


def _coeffs(**by_constraint: float) -> list:
    return b64({"index_type": "str", "index_name": "constraint", "data": [[k, v] for k, v in by_constraint.items()]},
               "map")


def _constraints(**senses: tuple[str, float]) -> tuple[list, list]:
    entities = [["constraint", name, None] for name in senses]
    values = [row for name, (sense, constant) in senses.items()
              for row in (["constraint", name, "sense", b64(sense, "str")],
                          ["constraint", name, "constant", b64(constant, "float")])]
    return entities, values


# ── D: a duration range (2-8 h) on a round_trip storage invested part by part ───────────────────────────────────
#
# Both invest costs (each part on its own).  dur_max: E - 8 F <= 0; dur_min: E - 2 F >= 0, on the capacities in
# service (constraint_capacity_coeff on the energy, constraint_flow_capacity_coeff on the flow).
#   upper: 18 steps; cheap in t1-t9; elec -1 in t10-t18.  The storage gives 9 MWh at elec, 9 / 0.9 = 10 from the
#   storage, so E 10; it charges 10 into the storage in 9 h, so F 10/9 (above the 1 MW discharge): 9 h.  dur_max
#   gives F >= 10 / 8 = 1.25.  E 10, F 1.25.
#   lower: 2 steps; cheap in t1; elec -10 in t2.  E 11.11 and F 11.11 (charge 11.11 in t1, discharge 10 at elec in
#   t2): 1 h.  dur_min gives E >= 2 F = 22.22.  E 22.22, F 11.11.
DURATION = _constraints(dur_max=("less_than", 0.0), dur_min=("greater_than", 0.0))
D_COEFFS = dict(constraint_capacity_coeff=_coeffs(dur_max=1.0, dur_min=1.0),
                constraint_flow_capacity_coeff=_coeffs(dur_max=-8.0, dur_min=-2.0))
D_STORAGE = dict(unit_size_energy=100.0, unit_size_flow=100.0, invest_cost_energy=1.0, invest_cost_flow=1.0, **INVEST)
D_CASES = {
    "upper": (dict(steps=18, inflow=[0.0] * 9 + [-1.0] * 9, cheap_avail=[1.0] * 9 + [0.0] * 9, peak=False,
                   invest=True), 10.0, 1.25, 10.0 / 9.0),
    "lower": (dict(steps=2, inflow=[0.0, -10.0], cheap_avail=[1.0, 0.0], peak=False, invest=True),
              200.0 / 9.0, 100.0 / 9.0, 100.0 / 9.0),
}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(D_CASES))
def test_duration_range_on_the_flow_capacity(tmp_path_factory, case) -> None:
    base, energy, flow, flow_without = D_CASES[case]
    step = _run(tmp_path_factory, _base(**base), _round_trip(**D_STORAGE, **D_COEFFS), f"d_{case}", DURATION)
    assert _capacity(step, "v_invest_n", "n", "S|state", 100.0) == pytest.approx(energy, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|flow", 100.0) == pytest.approx(flow, rel=1e-6)
    free = _run(tmp_path_factory, _base(**base), _round_trip(**D_STORAGE), f"d_{case}_free")
    assert _capacity(free, "v_invest_p", "p", "S|flow", 100.0) == pytest.approx(flow_without, rel=1e-6)


@pytest.mark.solver
def test_duration_range_twin(tmp_path_factory) -> None:
    """The lower case against node_is_the_storage + a connection carrying the same coefficients."""
    base = _base(**D_CASES["lower"][0])
    a = _run(tmp_path_factory, base, _round_trip(**D_STORAGE, **D_COEFFS), "d_lower", DURATION)
    twin = _rt_twin(dict(energy=100.0, flow=100.0, count=None, invest_cost_energy=1.0, storage_state_start=0.0,
                         constraint_capacity_coeff=D_COEFFS["constraint_capacity_coeff"], **INVEST,
                         connection=dict(invest_cost=1.0, constraint_capacity_coeff=D_COEFFS[
                             "constraint_flow_capacity_coeff"], **INVEST)))
    b = _run(tmp_path_factory, base, twin, "d_lower_twin", DURATION)
    assert _obj(a) == pytest.approx(_obj(b), rel=1e-9)
    assert _capacity(b, "v_invest_p", "p", "link", 100.0) == pytest.approx(100.0 / 9.0, rel=1e-6)


# ── M: a MW cap on a separate storage's charging capacity ───────────────────────────────────────────────────────
#
# H3 with every part on its own (E 53.33, C 13.33, D 10 without the cap).  cap: charging capacity <= 10.  The storage
# stores 4 x 10 = 40 in t1-t4 (E 40) and gives 40 x 0.75 = 30 at elec over t5-t8: D 7.5, 2.5 unserved per step.
@pytest.mark.solver
def test_mw_cap_on_the_charging_capacity(tmp_path_factory) -> None:
    storage = dict(unit_size_energy=100.0, unit_size_charge=100.0, unit_size_discharge=100.0, invest_cost_energy=1.0,
                   invest_cost_charge=1.0, invest_cost_discharge=1.0, charge_discharge_method="simultaneous_allowed",
                   **INVEST)
    step = _run(tmp_path_factory, _base(**R3_BASE),
                _separate(**storage, constraint_charge_capacity_coeff=_coeffs(cap=1.0)), "m_cap",
                _constraints(cap=("less_than", 10.0)))
    assert _capacity(step, "v_invest_n", "n", "S|state", 100.0) == pytest.approx(40.0, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|charge", 100.0) == pytest.approx(10.0, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|discharge", 100.0) == pytest.approx(7.5, rel=1e-6)


# ── T: tie_energy_power_ratio_method ─────────────────────────────────────────────────────────────────────────────
#
#   T1 round_trip, both invest costs (R3: E 44.44, F 11.11 on their own) + tie_by_unit_size: one count
#      max(0.4444, 0.1111): E 44.44, F 44.44.
#   T2 separate, all three invest costs (H3: E 53.33, C 13.33, D 10) + tie_by_unit_size: count 0.5333, each 53.33.
#   T3 round_trip, fixed costs only (tied by the cost rule: 44.44 each) + not_tied: E 44.44, F 11.11 (no invest cost:
#      each part is built at its fixed cost only, so as little as needed).
T_CASES = {
    "t1": ("round_trip", dict(unit_size_flow=100.0, invest_cost_energy=1.0, invest_cost_flow=1.0),
           "tie_by_unit_size", 400.0 / 9.0, {"S|flow": 400.0 / 9.0}),
    "t2": ("separate", dict(unit_size_charge=100.0, unit_size_discharge=100.0, invest_cost_energy=1.0,
                            invest_cost_charge=1.0, invest_cost_discharge=1.0,
                            charge_discharge_method="simultaneous_allowed"),
           "tie_by_unit_size", 160.0 / 3.0, {"S|charge": 160.0 / 3.0, "S|discharge": 160.0 / 3.0}),
    "t3": ("round_trip", dict(unit_size_flow=100.0, fixed_cost_energy=1.0, fixed_cost_flow=1.0),
           "not_tied", 400.0 / 9.0, {"S|flow": 100.0 / 9.0}),
}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(T_CASES))
def test_tie_method(tmp_path_factory, case) -> None:
    method, params, tie, energy, flows = T_CASES[case]
    build = _round_trip if method == "round_trip" else _separate
    step = _run(tmp_path_factory, _base(**R3_BASE),
                build(unit_size_energy=100.0, tie_energy_power_ratio_method=tie, **params, **INVEST), f"t_{case}")
    assert _capacity(step, "v_invest_n", "n", "S|state", 100.0) == pytest.approx(energy, rel=1e-6)
    for process, value in flows.items():
        assert _capacity(step, "v_invest_p", "p", process, 100.0) == pytest.approx(value, rel=1e-6), process


@pytest.mark.solver
def test_tied_units_pay_both_invest_costs(tmp_path_factory) -> None:
    """T1's objective: the tied unit pays invest_cost_energy on its 44.44 MWh and invest_cost_flow on its 44.44 MW.
    The same plant priced by the energy only (R3 tied_one_cost) and at no invest cost have the same dispatch, so the
    flow cost adds exactly what the energy cost adds (both 1, the same annuity)."""
    def obj(name, **params):
        return _obj(_run(tmp_path_factory, _base(**R3_BASE),
                         _round_trip(unit_size_energy=100.0, unit_size_flow=100.0, **params, **INVEST), name))

    both = obj("t_1", invest_cost_energy=1.0, invest_cost_flow=1.0, tie_energy_power_ratio_method="tie_by_unit_size")
    energy_only = obj("t_energy", invest_cost_energy=1.0)
    nothing = obj("t_free", invest_cost_energy=0.0, tie_energy_power_ratio_method="tie_by_unit_size")
    assert both - energy_only == pytest.approx(energy_only - nothing, rel=1e-6)


# ── the view: the coefficients' engine parameters, guards, notes (pure functions) ──────────────────────────────


def _view(method: str, warn: bool = False, **params):
    from flextool.engine.input._storage_view import build_storage_view

    params = {"unit_size_energy": 100.0, **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": method},
                              node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                              values=values, defaults={}, warn=warn)


def _values(part) -> dict:
    return {(cls, byname, name): v for cls, byname, name, v in part.values}


def test_round_trip_coefficients_land_on_the_connection() -> None:
    """In service, invested and retired on S|flow; with unit_conversion c the connection's capacity is in node units
    (unit_size_flow x c), so a coefficient per storage unit is / c."""
    coeffs = {"constraint_flow_capacity_coeff": 2.0, "constraint_flow_invested_capacity_coeff": 3.0,
              "constraint_flow_retired_capacity_coeff": 4.0}
    plain = _values(_view("round_trip", unit_size_flow=10.0, **coeffs).built_in["S"])
    assert plain[("connection", ("S|flow",), "constraint_capacity_coeff")] == 2.0
    assert plain[("connection", ("S|flow",), "constraint_invested_capacity_coeff")] == 3.0
    assert plain[("connection", ("S|flow",), "constraint_retired_capacity_coeff")] == 4.0
    converted = _values(_view("round_trip", unit_size_flow=10.0, unit_conversion=0.5, **coeffs).built_in["S"])
    assert converted[("connection", ("S|flow",), "constraint_capacity_coeff")] == 4.0
    assert converted[("connection", ("S|flow",), "virtual_unitsize")] == 5.0


def test_separate_coefficients_land_on_each_unit() -> None:
    names = {f"constraint_{p}{k}_capacity_coeff": (p, k) for p in ("charge", "discharge")
             for k in ("", "_invested", "_retired")}
    params = {name: float(i + 1) for i, name in enumerate(names)}
    values = _values(_view("separate", unit_size_charge=20.0, unit_size_discharge=15.0, unit_conversion=0.5,
                           **params).built_in["S"])
    for name, (p, k) in names.items():
        assert values[("unit", (f"S|{p}",), f"constraint{k}_capacity_coeff")] == params[name], name


@pytest.mark.parametrize(("method", "params", "match"), [
    ("separate", dict(unit_size_charge=20.0, unit_size_discharge=15.0, constraint_flow_capacity_coeff=1.0),
     "separate.*constraint_flow_capacity_coeff"),
    ("round_trip", dict(unit_size_flow=10.0, constraint_charge_invested_capacity_coeff=1.0),
     "round_trip.*constraint_charge_invested_capacity_coeff"),
    ("separate", dict(unit_size_charge=20.0, charge_discharge_method="charge_only",
                      constraint_discharge_capacity_coeff=1.0), "charge_only.*constraint_discharge_capacity_coeff"),
    ("node_is_the_storage", dict(tie_energy_power_ratio_method="not_tied"),
     "node_is_the_storage.*tie_energy_power_ratio_method"),
    ("round_trip", dict(unit_size_flow=10.0, invest_cost_energy=1.0, tie_energy_power_ratio_method="not_tied",
                        life_extension_years=5.0), "life_extension_years.*tie_by_unit_size instead of not_tied"),
    ("round_trip", dict(unit_size_flow=10.0, tie_energy_power_ratio_method="tie_by_size", life_extension_years=5.0),
     "tie_by_size, which this FlexTool does not know"),
])
def test_guards(method, params, match) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=match):
        _view(method, **params)


@pytest.mark.parametrize(("method", "params", "how"), [
    ("round_trip", dict(unit_size_flow=10.0, invest_cost_energy=1.0, invest_cost_flow=1.0,
                        tie_energy_power_ratio_method="tie_by_unit_size"),
     "invested together (tie_energy_power_ratio_method tie_by_unit_size: in the ratio of the unit sizes)"),
    ("round_trip", dict(unit_size_flow=10.0, tie_energy_power_ratio_method="not_tied"),
     "invested separately (tie_energy_power_ratio_method not_tied: each part on its own)"),
    ("separate", dict(unit_size_charge=20.0, unit_size_discharge=15.0, invest_cost_charge=1.0,
                      tie_energy_power_ratio_method="not_tied", charge_discharge_method="simultaneous_allowed"),
     "charge invested separately (tie_energy_power_ratio_method not_tied: each part on its own); discharge invested "
     "separately (tie_energy_power_ratio_method not_tied: each part on its own)"),
])
def test_w0314_names_the_tie_method(method, params, how) -> None:
    from tests._support.coded_warnings import capture_coded

    with capture_coded() as got:
        _view(method, warn=True, invest_method="invest_no_limit", **params)
    assert got.names("W-0314", how=how) == ["S"]


_HORIZON = "storage_solve_horizon_method {} is not use_reference_value"
_FIXED_END = "storage_start_end_method {} fixes the end of the model"
_TIED_END = "storage_binding_method {} ties the end to the start"
_USE = dict(storage_state_reference_value=0.5, storage_solve_horizon_method="use_reference_value")


@pytest.mark.parametrize(("params", "why"), [
    (dict(storage_state_reference_value=0.5), _HORIZON.format("free")),
    (dict(storage_state_reference_value=0.5, storage_solve_horizon_method="use_reference_price"),
     _HORIZON.format("use_reference_price")),
    (dict(storage_state_reference_value=0.5, storage_start_end_method="fix_end"), _HORIZON.format("free")),
    (_USE, None),
    (dict(storage_solve_horizon_method="use_reference_value"), None),
    (dict(storage_solve_horizon_method="use_reference_value", storage_start_end_method="fix_end"), None),
    (dict(_USE, storage_start_end_method="fix_end"), _FIXED_END.format("fix_end")),
    (dict(_USE, storage_start_end_method="fix_start_end"), _FIXED_END.format("fix_start_end")),
    (dict(_USE, storage_start_end_method="fix_start"), None),
    (dict(_USE, storage_start_end_method="fix_nothing"), None),
    *[(dict(_USE, storage_binding_method=m), _TIED_END.format(m))
      for m in ("bind_within_solve", "bind_within_period", "bind_within_timeblock",
                "bind_within_solve_blended_weights", "bind_within_period_blended_weights")],
    (dict(_USE, storage_binding_method="bind_intraperiod_blocks"),
     _TIED_END.format("bind_intraperiod_blocks") + " (except where a rolling_window solve holds the last period in "
     "part)"),
    (dict(_USE, storage_binding_method="bind_forward_only"), None),
    (dict(_USE, storage_binding_method="bind_forward_only_blended_weights"), None),
    (dict(_USE, storage_start_end_method="fix_end", storage_binding_method="bind_within_period"),
     _FIXED_END.format("fix_end")),
])
def test_w0319_names_why_the_reference_value_has_no_effect(params, why) -> None:
    """W-0319 names the storage whose storage_state_reference_value the engine does not use, and why: the horizon
    method is not use_reference_value, or the end is fixed (fix_end, fix_start_end) or tied to the start (the cyclic
    binding methods), which drop the reference end pin."""
    from tests._support.coded_warnings import capture_coded

    with capture_coded() as got:
        _view("node_is_the_storage", warn=True, **params)
    assert got.names("W-0319") == ([] if why is None else ["S"])
    if why is not None:
        assert got.names("W-0319", method=why.split()[1]) == ["S"]
        assert got.detail("W-0319", "S") == why


def test_w0319_takes_the_methods_from_the_defaults() -> None:
    """A storage class default binding method that is cyclic drops the reference of a storage without its own."""
    from flextool.engine.input._storage_view import build_storage_view
    from tests._support.coded_warnings import capture_coded

    values = {"unit_size_energy": {"S": 100.0}, **{k: {"S": v} for k, v in _USE.items()}}
    with capture_coded() as got:
        build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": "node_is_the_storage"},
                           node_types={"elec": "balance"}, unit_sizes=values["unit_size_energy"], values=values,
                           defaults={"storage_binding_method": "bind_within_timeblock"}, warn=True)
    assert got.names("W-0319", method="bind_within_timeblock") == ["S"]
    assert got.detail("W-0319", "S") == _TIED_END.format("bind_within_timeblock")


def test_w0318_storage_off_on_an_active_node(tmp_path_factory) -> None:
    """S (values in the scenario's alternative, class storage inactive by default, no entity alternative of its own)
    on node n_on (active in the scenario): W-0318 names it.  T on n_off (inactive in the alternative) is not named,
    nor is U, which has no values."""
    import json
    from pathlib import Path

    from spinedb_api.filters.scenario_filter import scenario_filter_config, scenario_filter_from_dict

    from flextool.input_derivation._validators import storages_with_values, warn_inactive_storages
    from flextool.update_flextool.db_migration import migrate_database
    from tests._support.coded_warnings import capture_coded
    from tests.db_utils import json_to_db
    from tests.engine._unit_db import BASE_FIXTURE_JSON, add_override_alternative, b64_auto

    data = json.loads(Path(BASE_FIXTURE_JSON).read_text(encoding="utf-8"))
    entities = [["node", "n_on", None], ["node", "n_off", None]]
    scenario = add_override_alternative(data, "w318", [["storage", s, "unit_size_energy", b64_auto(10.0)]
                                                       for s in ("S", "T")], ["init"], entities)
    data["entities"] += [["storage", s, None] for s in ("S", "T", "U")]
    data["entities"] += [["storage__node", [s, n], None] for s, n in (("S", "n_on"), ("T", "n_off"), ("U", "n_on"))]
    data["entity_alternatives"] = [row for row in data["entity_alternatives"] if row[1] != ["n_off"]]
    data["entity_alternatives"].append(["node", ["n_off"], "w318", False])
    work = tmp_path_factory.mktemp("w318")
    (work / "w318.json").write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(work / "w318.json", work / "w318.sqlite")
    migrate_database(url, keep_copy=False)
    with open_database_mapping(url) as db:
        linked = storages_with_values(db, scenario)
        assert linked == {"S": "n_on", "T": "n_off"}
        scenario_filter_from_dict(db, scenario_filter_config(scenario))
        with capture_coded() as got:
            warn_inactive_storages(db, linked)
    assert got.names("W-0318") == ["S"]


