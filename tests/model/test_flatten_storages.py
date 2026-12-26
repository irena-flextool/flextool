"""The storage flattening tool (``flextool-flatten-storages``, ``specs/release_4.8.0/st6/spec.md``,
``specs/release_4.8.0/storage_flow_only/spec.md``): an old ``node_is_the_storage`` storage on node ``bat`` with a
connection, or with a charging and / or a discharging unit of one flow capacity, to ``elec`` becomes a built-in
storage on ``elec``, and the model stays the same.

The connection cases are twins of ``tests/model/test_round_trip_storage.py``: the old pattern is that module's twin
builder, and the values the tool must write are the parameters that module gives its built-in storage for the same
hand-derived case (the hand values are in that module).  The unit cases are derived here.  The tool runs with
``storages=["bat"]``, so the storages of ``tests.json`` itself are left alone.  Both databases are solved: the
objectives agree to 1e-9 relative and the flows to 1e-7 (the old part's arcs against the internal ones).
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest
from spinedb_api import Map, from_database

from tests.engine._unit_db import BASE_FIXTURE_JSON, add_override_alternative, b64, b64_auto
from tests.model import test_round_trip_storage as rt
from tests.model.test_round_trip_storage import ETA, ONE_WAY, R1_BASE, _base, _flows, _obj, _tmap

pytestmark = pytest.mark.solver

RT_NAMES = {"bat|flow": "link", "bat|state": "bat"}
#: The arcs of the converted storage's connection as the old units' (the charge into bat, the discharge into elec).
UNIT_ARCS = {("bat|flow", "elec", "bat|state"): ("chg", "elec", "bat"),
             ("bat|flow", "bat|state", "elec"): ("dis", "bat", "elec")}


def _units(*, energy: float = 100.0, size: float = 22.5, count: float | None = 1.0, eta=ETA, eta_d=None,
           size_d: float | None = None, charge: bool = True, discharge: bool = True, unit: dict | None = None,
           node: dict | None = None, **storage):
    """``(entities, values)`` of an old storage: a ``node_is_the_storage`` storage on node ``bat``, unit ``chg``
    (elec -> bat) and unit ``dis`` (bat -> elec), each with efficiency *eta* (``dis`` *eta_d* when given) and unit size
    *size* (``dis`` *size_d* when given); *charge* / *discharge* False leaves the unit out.  *unit* values go on both
    units; *count* None: no existing."""
    from tests.db_utils import storage_rows

    ents, vals = storage_rows("bat", unit_size_energy=energy, number_of_existing_storages=count, pack=b64_auto,
                              described=True, storage_start_end_method="fix_start", **storage)
    entities = [["node", "bat", None], *ents]
    node_raw = {"node_type": "balance", "penalty_method": "off", **(node or {})}
    values = [*(["node", "bat", k, v if isinstance(v, list) else b64_auto(v)] for k, v in node_raw.items()), *vals]
    for name, given, efficiency, unit_size, source, sink in (
            ("chg", charge, eta, size, "elec", "bat"),
            ("dis", discharge, eta if eta_d is None else eta_d, size if size_d is None else size_d, "bat", "elec")):
        if not given:
            continue
        entities += [["unit", name, None], ["unit__inputNode", [name, source], None],
                     ["unit__outputNode", [name, sink], None]]
        raw = {"efficiency": efficiency, "virtual_unitsize": unit_size,
               **({"existing": count} if count is not None else {}), **(unit or {})}
        values += [["unit", name, k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items()]
    return entities, values


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _make(tmp_path_factory, name: str, base, part, *, alts: tuple = (), activity: tuple = (),
          entities: tuple = ()) -> tuple[Path, list]:
    """The database of tests.json + alternative *name* (*base* + *part*) and each further ``(alternative, values)``
    of *alts*, stacked on it; ``activity``: extra ``entity_alternatives`` rows; ``entities``: extra entities (no
    activity of their own).  Returns ``(path, scenarios)``."""
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db

    data = json.loads(Path(BASE_FIXTURE_JSON).read_text(encoding="utf-8"))
    chain = ["init"]
    scenarios = [add_override_alternative(data, name, base[1] + part[1], chain, base[0] + part[0])]
    chain.append(name)
    for alt, values in alts:
        scenarios.append(add_override_alternative(data, alt, values, list(chain)))
        chain.append(alt)
    data["entity_alternatives"] += [list(row) for row in activity]
    data["entities"] += [list(row) for row in entities]
    work = tmp_path_factory.mktemp(f"{name}_db")
    (work / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    url = json_to_db(work / f"{name}.json", work / f"{name}.sqlite")
    migrate_database(url, keep_copy=False)
    return work / f"{name}.sqlite", scenarios


def _flatten(path: Path, **kwargs):
    from flextool.update_flextool.flatten_storages import flatten_database

    out = path.with_name(path.stem + "_flattened.sqlite")
    return out, flatten_database(path, out, storages=["bat"], **kwargs)


def _solve(tmp_path_factory, path: Path, scenario: str):
    from tests.engine._unit_db import run

    steps = run(tmp_path_factory, f"sqlite:///{path.as_posix()}", scenario)
    return list(steps.values())[-1]


def _plain(x):
    if isinstance(x, Map):
        return [[str(i), _plain(v)] for i, v in zip(x.indexes, x.values)]
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def _unpack(packed: list):
    return _plain(from_database(base64.b64decode(packed[0]), packed[1]))


def _written(path: Path, cls: str = "storage", byname: tuple = ("bat",)) -> dict[tuple[str, str], object]:
    """``{(parameter, alternative): value}`` of the entity in the converted database."""
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        return {(pv["parameter_definition_name"], pv["alternative_name"]): _plain(pv["parsed_value"])
                for pv in db.find_parameter_values(entity_class_name=cls) if tuple(pv["entity_byname"]) == byname}


def _entities(path: Path, cls: str) -> set[tuple]:
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        return {tuple(e["entity_byname"]) for e in db.get_items("entity", entity_class_name=cls)}


def _assert_same_model(a, b, names: dict) -> None:
    """*a* (old) and *b* (converted) agree: objective 1e-9 relative, every flow 1e-7 after mapping *b*'s internal
    names to the old ones (*names*: entity names, or whole arcs as :data:`UNIT_ARCS`)."""
    assert _obj(b) == pytest.approx(_obj(a), rel=1e-9)
    fa, fb = _flows(a), _flows(b)
    mapped = {names.get(key, tuple(names.get(x, x) for x in key)): v for key, v in fb.items()}
    for key, values in fa.items():
        assert mapped.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key
    for key, values in mapped.items():
        assert fa.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key


def _check_written(out: Path, name: str, expected: dict) -> None:
    written = _written(out)
    for param, value in expected.items():
        got = written.get((param, name))
        want = _unpack(value) if isinstance(value, list) else _plain(value)
        assert got == (pytest.approx(want, rel=1e-15) if isinstance(want, float) else want), param


def _converted_twin(tmp_path_factory, case: str, name: str):
    """``(old database, scenario, converted database, result)`` of the twin *case* of ``test_round_trip_storage``."""
    base, _built_in, twin = rt.TWINS[case]
    path, (scenario,) = _make(tmp_path_factory, name, base, rt._twin_parts(twin))
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    assert ("bat",) not in _entities(out, "node")
    assert ("bat", "elec") in _entities(out, "storage__node")
    return path, scenario, out, result


def _twin_case(tmp_path_factory, case: str, name: str, expected: dict, names: dict):
    path, scenario, out, result = _converted_twin(tmp_path_factory, case, name)
    _check_written(out, name, expected)
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, names)
    return result, old, new


# ── round_trip from a connection (the twins of test_round_trip_storage) ─────────────────────────────────────────


def _rt_expected(case: str) -> dict:
    """What the tool writes: the built-in case's parameters (its ``storage_method``, ``efficiency`` 0.9² = 0.81 of a
    round trip or 0.9 of a one-way storage, ``unit_size_flow`` the connection's unit size); the size and state values
    already on the storage stay as they are."""
    built_in = dict(rt.TWINS[case][1])
    built_in.pop("storage_state_start", None)
    one_way = built_in.get("storage_method") in ONE_WAY
    return {"storage_method": "round_trip_simultaneous_allowed", "efficiency": ETA if one_way else ETA * ETA,
            **built_in}


@pytest.mark.parametrize("case", list(rt.TWINS))
def test_round_trip_twins_become_the_built_in_storage(tmp_path_factory, case) -> None:
    """The converted storage has every parameter of the built-in storage of the case and no other.  That the two give
    the model of the old pattern is ``test_round_trip_storage``'s test on the same cases; the conversion is solved in
    the other tests here, and for these cases at night."""
    _path, _scenario, out, _result = _converted_twin(tmp_path_factory, case, f"f_{case}")
    built_in = {"storage_state_start": 0.0, **rt.TWINS[case][1]}
    expected = {name: _unpack(value) for cls, _storage, name, value in rt._round_trip(**built_in)[1]
                if cls == "storage"}
    if case == "r3_separate":   # the old pattern says that there is none, the built-in case leaves it out: the default
        expected["number_of_existing_storages"] = 0.0
    written = {name: value for (name, alternative), value in _written(out).items() if alternative == f"f_{case}"}
    assert written == {name: pytest.approx(v, rel=1e-15) if isinstance(v, float) else v for name, v in expected.items()}


@pytest.mark.nightly_heavy
@pytest.mark.parametrize("case", list(rt.TWINS))
def test_round_trip_twins_convert_to_the_same_model(tmp_path_factory, case) -> None:
    _twin_case(tmp_path_factory, case, f"f_{case}", _rt_expected(case), RT_NAMES)


def test_inflow_keeps_the_spill_and_reports_the_dropped_slack(tmp_path_factory) -> None:
    """R5's twin: bat has penalty_method regular, so it can also add energy at 10 000; the built-in storage with a
    positive inflow has only the spill (question 1: converted, the dropped side reported)."""
    result, _old, _new = _twin_case(tmp_path_factory, "r5", "f_r5_slack", _rt_expected("r5"), RT_NAMES)
    assert result.converted["bat"].dropped_slack == {"up"}
    assert "slack" in result.report_text() and "adds energy" in result.report_text()


# R1 with the connection's no_losses_no_variable_cost: the efficiency is ignored, so rte 1.  t1 charge 22.5 (cheap
# 22.5), t2 discharge 22.5, peak 57.5: 22.5 * 10 + 57.5 * 100 = 5975 (R1's 6225 at eta 0.9).
# variable_cost_only with cost 2 at efficiency 0.9 is the regular connection with a cost (its internal method
# differs only in name): R6 both_directions, 6225 + 22.5 * 2 + 20.25 * 2 = 6310.5.
@pytest.mark.parametrize("transfer, extra, written, cost", [
    ("no_losses_no_variable_cost", {}, {"efficiency": 1.0}, 5975.0),
    ("variable_cost_only", {"other_operational_cost": 2.0},
     {"efficiency": ETA * ETA, "other_operational_cost": 2.0,
      "other_operational_cost_method": "both_directions"}, 6310.5),
])
def test_transfer_methods_without_a_built_in_name(tmp_path_factory, transfer, extra, written, cost) -> None:
    sizes = dict(energy=100.0, flow=22.5, storage_state_start=0.0)
    path, (scenario,) = _make(tmp_path_factory, f"f_{transfer}", _base(**R1_BASE),
                              rt._twin(transfer=transfer, connection=extra, **sizes))
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    _check_written(out, f"f_{transfer}", {"storage_method": "round_trip_simultaneous_allowed", **written})
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, RT_NAMES)
    ref_path, (ref_scenario,) = _make(tmp_path_factory, "f_k", _base(**R1_BASE), rt._twin(**sizes))
    k = _obj(_solve(tmp_path_factory, ref_path, ref_scenario)) / 6225.0
    assert _obj(new) == pytest.approx(k * cost, rel=1e-9)


def test_scenarios_keep_their_efficiency(tmp_path_factory) -> None:
    """M1: efficiency 0.9 in f_m1, 0.8 in f_m1_low (stacked).  Written 0.81 and 0.64 in the same alternatives.
    Low: t1 charge 22.5 drawing 22.5 / 0.8 = 28.125; t2 the 22.5 stored give 18 at elec, peak 62;
    28.125 * 10 + 62 * 100 = 6481.25."""
    sizes = dict(energy=100.0, flow=22.5, storage_state_start=0.0)
    path, scenarios = _make(tmp_path_factory, "f_m1", _base(**R1_BASE), rt._twin(**sizes),
                            alts=(("f_m1_low", [["connection", "link", "efficiency", b64_auto(0.8)]]),))
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    written = _written(out)
    assert written[("efficiency", "f_m1")] == pytest.approx(0.81, rel=1e-15)
    assert written[("efficiency", "f_m1_low")] == pytest.approx(0.64, rel=1e-15)
    objectives = []
    for scenario in scenarios:
        old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
        _assert_same_model(old, new, RT_NAMES)
        objectives.append(_obj(new))
    assert objectives[1] / objectives[0] == pytest.approx(6481.25 / 6225.0, rel=1e-9)


def test_a_cancelled_existing_is_no_capacity(tmp_path_factory) -> None:
    """f_none (stacked on R1) cancels the capacity: ``existing`` of the connection and ``number_of_existing_storages``
    are null.  The connection then has no capacity, as the storage, so the storage converts and both databases cost
    the same: R1's 6225 in f_cancel, and 80 MW at 100 in f_none without the storage."""
    sizes = dict(energy=100.0, flow=22.5, storage_state_start=0.0)
    path, scenarios = _make(tmp_path_factory, "f_cancel", _base(**R1_BASE), rt._twin(**sizes),
                            alts=(("f_none", [["connection", "link", "existing", b64(None, None)],
                                              ["storage", "bat", "number_of_existing_storages", b64(None, None)]]),))
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    objectives = []
    for scenario in scenarios:
        old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
        _assert_same_model(old, new, RT_NAMES)
        objectives.append(_obj(new))
    assert objectives[1] / objectives[0] == pytest.approx(8000.0 / 6225.0, rel=1e-9)


# ── units of one flow capacity ───────────────────────────────────────────────────────────────────────────────────
#
# A charging and a discharging unit of the same size (22.5) and efficiency (0.9): one flow capacity with 0.9 each way,
# a round trip of 0.81, both directions at once as the two units (round_trip_simultaneous_allowed).  R1's load:
# t1 22.5 into bat (drawing 25), t2 the 22.5 stored give 20.25 at elec; peak 59.75.
# One discharging unit (efficiency 0.9, 200 MW) from a full bat (100 MWh), elec -200 in one step: discharge_only with
# efficiency 0.9 (one way): the 100 MWh give 90 at elec, peak 110.


def test_a_charging_and_a_discharging_unit_of_one_size_become_a_round_trip(tmp_path_factory) -> None:
    path, (scenario,) = _make(tmp_path_factory, "f_units", _base(**R1_BASE), _units(storage_state_start=0.0))
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    _check_written(out, "f_units", {"storage_method": "round_trip_simultaneous_allowed", "efficiency": ETA * ETA,
                                    "unit_size_flow": 22.5})
    assert not _entities(out, "unit") & {("chg",), ("dis",)}
    assert result.converted["bat"].renames == {"bat": "bat|state", "chg": "bat|flow", "dis": "bat|flow"}
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, UNIT_ARCS)
    flows = _flows(new)
    assert flows[("bat|flow", "elec", "bat|state")][:2] == pytest.approx([22.5, 0.0], abs=1e-6)
    assert flows[("bat|flow", "bat|state", "elec")][:2] == pytest.approx([0.0, 20.25], abs=1e-6)


def test_one_discharging_unit_becomes_discharge_only_with_its_efficiency(tmp_path_factory) -> None:
    path, (scenario,) = _make(tmp_path_factory, "f_dis_only", _base(1, [-200.0]),
                              _units(size=200.0, charge=False, storage_state_start=1.0))
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    _check_written(out, "f_dis_only", {"storage_method": "discharge_only", "efficiency": ETA, "unit_size_flow": 200.0})
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, UNIT_ARCS)
    assert _flows(new)[("bat|flow", "bat|state", "elec")][0] == pytest.approx(90.0, abs=1e-6)
    assert _flows(new)[("peak", "peak", "elec")][0] == pytest.approx(110.0, abs=1e-6)


@pytest.mark.parametrize("case, part, reason", [
    ("efficiencies", lambda: _units(eta=0.8, eta_d=0.75, storage_state_start=0.0), "different efficiencies"),
    ("sizes", lambda: _units(size_d=15.0, storage_state_start=0.0), "one flow capacity for both"),
    ("invested_apart", lambda: _units(count=None, invest_method="invest_no_limit", invest_cost_energy=1.0,
                                      lifetime_technical=20.0, storage_state_start=0.0,
                                      unit=dict(invest_cost=1.0, invest_method="invest_no_limit",
                                                lifetime_technical=20.0)), "invested on their own"),
    ("availability", lambda: _units(unit={"availability": 0.5}, storage_state_start=0.0),
     "another availability than the storage"),
])
def test_units_that_are_not_one_flow_capacity_stay_as_they_are(tmp_path_factory, case, part, reason) -> None:
    """Efficiencies 0.8 and 0.75 (no square root of one round trip each way), sizes 22.5 and 15, two units each
    invested on its own (two capacities) or an availability the storage does not have: left alone, with the
    reason."""
    path, _scenarios = _make(tmp_path_factory, f"x_units_{case}", _base(**R1_BASE), part())
    _out, result = _flatten(path)
    assert not result.converted
    assert reason in " ".join(result.refused["bat"]), result.refused


# ── refusals ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _rt_twin(**kwargs):
    return rt._twin(energy=100.0, flow=22.5, storage_state_start=0.0, **kwargs)


def _with(part, entities=(), values=()):
    return part[0] + [list(e) for e in entities], part[1] + [list(v) for v in values]


def _drop(part, cls: str, name: str, param: str):
    return part[0], [v for v in part[1] if not (v[0] == cls and v[1] == name and v[2] == param)]


REFUSALS = {
    "second_connection": (_with(_rt_twin(), [["connection", "link2", None],
                                             ["connection__node__node", ["link2", "elec", "bat"], None]],
                                [["connection", "link2", "existing", b64_auto(10.0)]]),
                          "connection link2"),
    "min_load": (_units(unit={"min_load": 0.2}, storage_state_start=0.0), "min_load"),
    "lifetime": (_rt_twin(connection={"lifetime_technical": 30.0}), "lifetime_technical"),
    "part_limit": (_rt_twin(connection={"invest_method": "invest_total", "invest_max_total": 10.0}),
                   "limits its flow capacity with invest_max_total"),
    "two_way_profile": (_with(_rt_twin(), [["connection__profile", ["link", "wind_profile"], None]],
                              [["connection__profile", ["link", "wind_profile"], "profile_method",
                                b64("upper_limit", "str")]]), "profile"),
    "non_sync_group": (_with(_rt_twin(), [["group", "g_ns", None], ["group__node", ["g_ns", "bat"], None]],
                             [["group", "g_ns", "has_non_synchronous", b64("yes", "str")]]), "has_non_synchronous"),
    "stochastic_node_only": (_with(_rt_twin(), [["group", "g_st", None], ["group__node", ["g_st", "elec"], None]],
                                   [["group", "g_st", "include_stochastics", b64("yes", "str")]]), "g_st"),
    "life_extension": (_rt_twin(connection={"life_extension_years": 5.0}), "life_extension_years"),
    "existing_flow_without_energy": (_drop(_rt_twin(connection={"existing": 2.0}), "storage", "bat",
                                           "number_of_existing_storages"), "existing"),
    # bat in kg: the units' efficiencies carry the unit conversion, which one efficiency cannot
    "kg_node": (_units(node={"unit_of_measure": "kg"}, storage_state_start=0.0), "another unit"),
    "reserve_on_one_unit": (_with(_units(storage_state_start=0.0),
                                  [["reserve__upDown__unit__node", ["primary", "up", "dis", "elec"], None]],
                                  [["reserve__upDown__unit__node", ["primary", "up", "dis", "elec"], "max_share",
                                    b64_auto(0.5)]]), "reserve"),
    # an efficiency above 1 between two nodes in the same unit is a unit conversion: no storage efficiency
    "efficiency_above_one": (_units(eta=1.2, storage_state_start=0.0), "outside (0, 1]"),
    "storage_life_extension": (_rt_twin(life_extension_years=5.0), "life_extension_years"),
    # a reserve requirement on a group of bat's (the group's demand counts bat's inflow)
    "reserve_group": (_with(_rt_twin(), [["group", "g_res", None], ["group__node", ["g_res", "bat"], None],
                                         ["reserve__upDown__group", ["primary", "up", "g_res"], None]]),
                      "reserve__upDown__group"),
    # bat without slack and with an inflow: the built-in storage would get a spill
    "slack_added": (_rt_twin(node={"inflow": _tmap([10.0, 10.0])}), "penalty_method off"),
    "node_not_balance": (_rt_twin(), "not a balance node"),
}
#: The base of a refusal case when it is not R1's.
REFUSAL_BASES = {"node_not_balance": (_base(**R1_BASE)[0], [v if v[:3] != ["node", "elec", "node_type"] else
                                                            ["node", "elec", "node_type",
                                                             b64("balance_within_period", "str")]
                                                            for v in _base(**R1_BASE)[1]])}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_storage_that_cannot_be_carried_exactly_is_left_alone(tmp_path_factory, case) -> None:
    part, reason = REFUSALS[case]
    path, _scenarios = _make(tmp_path_factory, f"x_{case}", REFUSAL_BASES.get(case, _base(**R1_BASE)), part)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    out, result = _flatten(path)
    assert not result.converted
    assert reason in " ".join(result.refused["bat"]), result.refused
    assert not out.exists()                     # nothing converted: no copy
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_a_scenario_whose_values_cannot_be_written_per_alternative_is_named(tmp_path_factory) -> None:
    """no_losses_no_variable_cost in x_mix_a ignores every efficiency below it, but x_mix_b (stacked above) gives
    the efficiency 0.8: in scenario x_mix_b_test the old model has rte 1 (the method wins) while the written
    alternatives would resolve to 0.64.  The storage is left alone and the scenario named."""
    path, _scenarios = _make(tmp_path_factory, "x_mix", _base(**R1_BASE), _rt_twin(),
                             alts=(("x_mix_a", [["connection", "link", "transfer_method",
                                                 b64("no_losses_no_variable_cost", "str")]]),
                                   ("x_mix_b", [["connection", "link", "efficiency", b64_auto(0.8)]])))
    _out, result = _flatten(path)
    assert not result.converted
    assert "x_mix_b_test" in " ".join(result.refused["bat"])


def test_a_part_active_where_the_storage_is_not_is_refused(tmp_path_factory) -> None:
    path, _scenarios = _make(tmp_path_factory, "x_act", _base(**R1_BASE), _rt_twin(),
                             alts=(("x_act_off", []),),
                             activity=(["storage", ["bat"], "x_act_off", False], ["node", ["bat"], "x_act_off", False]))
    _out, result = _flatten(path)
    assert not result.converted
    assert "x_act_off_test" in " ".join(result.refused["bat"]) and "link" in " ".join(result.refused["bat"])


def test_command_line_writes_the_report_and_never_overwrites(tmp_path_factory) -> None:
    from flextool.cli.cmd_flatten_storages import main

    path, _scenarios = _make(tmp_path_factory, "x_cli", _base(**R1_BASE), _rt_twin())
    out = path.with_name(path.stem + "_flattened.sqlite")
    assert main([str(path), "--storages", "bat", "--dry-run"]) == 0
    assert not out.exists()
    report = path.with_name(path.stem + "_flattened.flatten_storages.txt").read_text(encoding="utf-8")
    assert ("converted: storage bat: round_trip_simultaneous_allowed on node elec (from node bat and connection link)"
            in report)
    out.write_bytes(b"")
    assert main([str(path), "--storages", "bat"]) == 1
    assert out.read_bytes() == b""


@pytest.mark.parametrize("case", ["signed_with_cost", "no_inflow", "units_without_efficiency"])
def test_values_the_old_model_ignores_or_defaults(tmp_path_factory, case) -> None:
    """A no_losses_no_variable_cost connection does not use its cost: none is written.  An inflow under
    inflow_method no_inflow is not read: none is written.  A unit without an efficiency has 1, as the storage's
    missing efficiency."""
    sizes = dict(energy=100.0, flow=22.5, storage_state_start=0.0)
    part = {"signed_with_cost": rt._twin(transfer="no_losses_no_variable_cost",
                                         connection={"other_operational_cost": 2.0}, **sizes),
            "no_inflow": rt._twin(node={"inflow": _tmap([10.0, 10.0]), "inflow_method": "no_inflow"}, **sizes),
            "units_without_efficiency": _drop(_drop(_units(storage_state_start=0.0), "unit", "chg", "efficiency"),
                                              "unit", "dis", "efficiency")}[case]
    path, (scenario,) = _make(tmp_path_factory, f"f_{case}", _base(**R1_BASE), part)
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    written = {param for param, _alt in _written(out)}
    unwanted = {"signed_with_cost": {"other_operational_cost", "other_operational_cost_method"},
                "no_inflow": {"inflow"},
                "units_without_efficiency": {"efficiency"}}[case]
    assert not written & unwanted
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, UNIT_ARCS if case == "units_without_efficiency" else RT_NAMES)


# A built-in storage B2 on elec, active only in the stacked alternative <name>_b2.  Where bat is active in that
# scenario too, B2 and the converted bat would share elec only there; where bat is off in it, nothing blocks.
B2_ENTITIES = (["storage", "B2", None], ["storage__node", ["B2", "elec"], None])


def _b2_values() -> list:
    return [["storage", "B2", k, b64_auto(v)] for k, v in (("storage_method", "round_trip_combined_limit"),
                                                           ("unit_size_energy", 10.0), ("unit_size_flow", 1.0))]


@pytest.mark.parametrize("bat_in_b2_scenario", [False, True])
def test_another_storage_on_the_node_blocks_only_where_both_are_active(tmp_path_factory, bat_in_b2_scenario) -> None:
    name = f"x_b2_{bat_in_b2_scenario}"
    off = () if bat_in_b2_scenario else tuple([cls, [ent], f"{name}_b2", False]
                                             for cls, ent in (("storage", "bat"), ("node", "bat"),
                                                              ("connection", "link")))
    path, scenarios = _make(tmp_path_factory, name, _base(**R1_BASE), _rt_twin(),
                            alts=((f"{name}_b2", _b2_values()),), entities=B2_ENTITIES,
                            activity=(["storage", ["B2"], f"{name}_b2", True], *off))
    _out, result = _flatten(path)
    if bat_in_b2_scenario:
        assert not result.converted
        assert f"{name}_b2_test" in " ".join(result.refused["bat"]) and "B2" in " ".join(result.refused["bat"])
    else:
        assert list(result.converted) == ["bat"], result.report_text()


# ── a kW / kWh tie constraint becomes tie_energy_power_ratio_method ──────────────────────────────────────────────
#
# A 4.7 battery that ties invested power to invested energy with a user constraint (equal, constant 0), as the
# FlexTool 2 importer writes it: the connection's (or the discharging unit's) constraint_invested_capacity_coeff 1 and
# the storage's -h (its constraint_energy_invested_capacity_coeff since data version 85).  Converted: tie_by_unit_size
# with unit_size_flow = h x unit_size_energy (no existing capacity), the constraint and the storage's entry for it
# removed, the invest costs as they were (no zero fill).  R3's load (cheap t1-t4, elec -10 in t5-t8; E >= 44.44,
# F >= 11.11 on their own), h 0.5, invest costs 1 on each part:
#   connection: F = 0.5 E, so E 44.44, F 22.22 in both models; unit_size_flow 50.
#   units (efficiency 0.9 each), the importer's two rows: storage_link (dis 1, storage -0.5) and charger_link (dis 1,
#   chg -1): D = 0.5 E, C = D, one flow capacity F = C = D, so E 44.44, F 22.22; unit_size_flow 50 and
#   invest_cost_flow 1 + 1 = 2 (each unit was paid per kW of the same capacity).


def _tie_map(**coeffs: float) -> list:
    return b64({"index_type": "str", "index_name": "constraint", "data": [[k, v] for k, v in coeffs.items()]}, "map")


def _tie_constraints(*names: str):
    return ([["constraint", n, None] for n in names],
            [row for n in names for row in (["constraint", n, "sense", b64("equal", "str")],
                                            ["constraint", n, "constant", b64(0.0, "float")])])


# lifetime_method reinvest_automatic: the default before data version 86, which these cases were written for.
TIE_INVEST = dict(invest_method="invest_no_limit", lifetime_technical=20.0, lifetime_method="reinvest_automatic")


def _rt_tied(h: float = 0.5, count=None, **extra):
    part = rt._twin_parts(dict(energy=100.0, flow=100.0, count=count, invest_cost_energy=1.0, storage_state_start=0.0,
                               constraint_energy_invested_capacity_coeff=_tie_map(tie=-h), **TIE_INVEST, **extra,
                               connection=dict(invest_cost=1.0, constraint_invested_capacity_coeff=_tie_map(tie=1.0),
                                               **TIE_INVEST)))
    cons = _tie_constraints("tie")
    return part[0] + cons[0], part[1] + cons[1]


def _units_tied():
    part = _units(size=100.0, count=None, storage_state_start=0.0, invest_cost_energy=1.0,
                  constraint_energy_invested_capacity_coeff=_tie_map(storage_link=-0.5), **TIE_INVEST,
                  unit=dict(invest_cost=1.0, **TIE_INVEST))
    values = part[1] + [["unit", "dis", "constraint_invested_capacity_coeff",
                         _tie_map(charger_link=1.0, storage_link=1.0)],
                        ["unit", "chg", "constraint_invested_capacity_coeff", _tie_map(charger_link=-1.0)]]
    cons = _tie_constraints("storage_link", "charger_link")
    return part[0] + cons[0], values + cons[1]


@pytest.mark.parametrize("method", ["connection", "units"])
def test_a_tie_constraint_becomes_tie_by_unit_size(tmp_path_factory, method) -> None:
    from tests.model.test_round_trip_storage import R3_BASE, _capacity

    part, names, cost = ((_rt_tied(), RT_NAMES, 1.0) if method == "connection" else (_units_tied(), UNIT_ARCS, 2.0))
    energy, parts = 400.0 / 9.0, {"bat|flow": 200.0 / 9.0}
    path, (scenario,) = _make(tmp_path_factory, f"f_tie_{method}", _base(**R3_BASE), part)
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    _check_written(out, f"f_tie_{method}", {"tie_energy_power_ratio_method": "tie_by_unit_size",
                                            "unit_size_flow": 50.0, "invest_cost_flow": cost})
    written = {param for param, _alt in _written(out)}
    assert "constraint_energy_invested_capacity_coeff" not in written
    assert not _entities(out, "constraint") & {("tie",), ("storage_link",), ("charger_link",)}
    assert "tie_energy_power_ratio_method" in result.report_text()
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, names)
    assert _capacity(new, "v_invest_n", "n", "bat|state", 100.0) == pytest.approx(energy, rel=1e-6)
    for process, value in parts.items():
        assert _capacity(new, "v_invest_p", "p", process, 50.0) == pytest.approx(value, rel=1e-6), process


def _with_invest_method(part, method: str):
    """*part* with ``invest_method`` *method* on the storage and the connection."""
    rows = [v if not (v[1] in ("bat", "link") and v[2] == "invest_method") else [*v[:3], b64(method, "str")]
            for v in part[1]]
    return part[0], rows


@pytest.mark.parametrize("case, reason", [
    # one existing unit: the connection's existing 100 MW per 100 MWh is the ratio 1, the constraint says 0.5
    ("existing_ratio", "cannot match exactly"),
    # the old row ties only the investment; a tied built-in storage also retires together
    ("retire", "allows retirement"),
    # no unit_size_energy to set the flow size from (a refusal, not a crash)
    ("no_energy_size", "no unit_size_energy above 0"),
])
def test_a_tie_constraint_that_cannot_be_carried_is_refused(tmp_path_factory, case, reason) -> None:
    from tests.model.test_round_trip_storage import R3_BASE

    part = {"existing_ratio": lambda: _rt_tied(count=1.0),
            "retire": lambda: _with_invest_method(_rt_tied(), "invest_retire_no_limit"),
            "no_energy_size": lambda: _drop(_rt_tied(), "storage", "bat", "unit_size_energy")}[case]()
    path, _scenarios = _make(tmp_path_factory, f"x_tie_{case}", _base(**R3_BASE), part)
    _out, result = _flatten(path)
    assert not result.converted
    assert reason in " ".join(result.refused["bat"]), result.refused


# ── --rename and the report ──────────────────────────────────────────────────────────────────────────────────────


def test_rename_gives_the_converted_storage_its_new_name(tmp_path_factory) -> None:
    """R1's twin with --rename bat=bat_new: the copy has storage bat_new on elec (no storage bat); the report's
    summary names the old node, the new storage and its node; the internal names follow the new name."""
    path, (scenario,) = _make(tmp_path_factory, "f_rename", _base(**R1_BASE), _rt_twin())
    out, result = _flatten(path, renames={"bat": "bat_new"})
    assert list(result.converted) == ["bat"], result.report_text()
    assert ("bat_new",) in _entities(out, "storage") and ("bat",) not in _entities(out, "storage")
    assert ("bat_new", "elec") in _entities(out, "storage__node")
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{out.as_posix()}") as db:
        assert [e["name"] for e in db.get_items("entity", entity_class_name="storage__node")
                if tuple(e["entity_byname"]) == ("bat_new", "elec")] == ["bat_new__elec"]
    assert "bat -> storage bat_new (round_trip_simultaneous_allowed) on node elec" in result.report_text()
    assert result.converted["bat"].renames == {"bat": "bat_new|state", "link": "bat_new|flow"}
    assert _written(out, byname=("bat_new",))[("storage_method", "f_rename")] == "round_trip_simultaneous_allowed"
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, {"bat_new|flow": "link", "bat_new|state": "bat"})


@pytest.mark.parametrize("active", [True, False])
def test_a_connection_reserve_becomes_the_storage_reserve(tmp_path_factory, active) -> None:
    """R1 of the storage reserves (elec -50 met by cheap, bat half full, its discharge costs 1, reservation 20 from
    ``link`` with max_share 1): the connection's ``reserve__upDown__connection__node (rs, up, link, elec)`` becomes
    ``reserve__upDown__storage (rs, up, bat)`` with its max_share, and the storage holds the 20 at elec as the
    connection did (22.5 - d >= 20: d 2.5).  With the link inactive in the alternative the new link is inactive there
    too: neither model holds reserve (shortfall 20)."""
    from tests.model.test_storage_reserves import _group, _inactive_provider, _join, _provider, _reserve, _shortfall

    twin = rt._twin(energy=100.0, flow=22.5, storage_state_start=0.5, connection=dict(other_operational_cost=1.0))
    provider = _provider if active else _inactive_provider
    name = f"f_reserve_{'on' if active else 'off'}"
    part = _join(twin, _group(reservation=20.0), provider("reserve__upDown__connection__node", "link", max_share=1.0))
    path, (scenario,) = _make(tmp_path_factory, name, _base(**R1_BASE), part)
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    assert _entities(out, "reserve__upDown__storage") == {("rs", "up", "bat")}
    assert ("rs", "up", "link", "elec") not in _entities(out, "reserve__upDown__connection__node")
    assert _written(out, "reserve__upDown__storage", ("rs", "up", "bat"))[("max_share", name)] == 1.0
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, RT_NAMES)
    held = 20.0 if active else 0.0
    assert _reserve(old, "link") == pytest.approx(held, abs=1e-6)
    assert _reserve(new, "bat|flow") == pytest.approx(held, abs=1e-6)
    assert _shortfall(new) == pytest.approx(20.0 - held, abs=1e-6)


@pytest.mark.parametrize("node", ["elec", "bat"])
def test_a_connection_in_a_flow_group_becomes_the_storage_member(tmp_path_factory, node) -> None:
    """F1 of ``tests/model/test_flowgroup_storage.py`` as its twin (R1; fg max_instant_flow 9 on ``link`` at elec):
    ``flowGroup__connection__node (fg, link, elec)`` becomes ``flowGroup__storage (fg, bat)`` and the model stays
    the same (the discharge at elec capped at 9).  The connection's flow at bat (the storage side) has no built-in
    counterpart: the storage is left as it is."""
    from tests.model.test_flowgroup_storage import _flow_group

    twin = rt._twin(energy=100.0, flow=22.5, storage_state_start=0.0)
    group = _flow_group(("flowGroup__connection__node", ["link", node]), max_instant_flow=9.0)
    path, (scenario,) = _make(tmp_path_factory, f"f_flowgroup_{node}", _base(**R1_BASE),
                              (twin[0] + group[0], twin[1] + group[1]))
    out, result = _flatten(path)
    if node == "bat":
        assert not result.converted
        assert "flowGroup__connection__node fg__link__bat" in result.report_text()
        return
    assert list(result.converted) == ["bat"], result.report_text()
    assert _entities(out, "flowGroup__storage") == {("fg", "bat")}
    assert not _entities(out, "flowGroup__connection__node") & {("fg", "link", "elec")}
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, RT_NAMES)
    assert _flows(new)[("bat|flow", "bat|state", "elec")][1] == pytest.approx(9.0, abs=1e-6)


@pytest.mark.parametrize("members", [("chg", "dis"), ("chg",)])
def test_units_in_a_flow_group_become_the_storage_member(tmp_path_factory, members) -> None:
    """The unit twin of the flow-group case (R1; fg max_instant_flow 9 at elec): with both units' flows at elec in
    fg (the charging draw and the discharge) the storage's net flow at elec is the member, the same model (the
    discharge capped at 9); with only the charging unit's flow in fg the storage is left as it is."""
    from tests.model.test_flowgroup_storage import _flow_group

    units = _units(storage_state_start=0.0)
    group = _flow_group(*(("flowGroup__unit__node", [u, "elec"]) for u in members), max_instant_flow=9.0)
    path, (scenario,) = _make(tmp_path_factory, f"f_flowgroup_units_{len(members)}", _base(**R1_BASE),
                              (units[0] + group[0], units[1] + group[1]))
    out, result = _flatten(path)
    if members == ("chg",):
        assert not result.converted
        assert "flowGroup fg has the flows at elec of chg but not of dis" in result.report_text()
        return
    assert list(result.converted) == ["bat"], result.report_text()
    assert _entities(out, "flowGroup__storage") == {("fg", "bat")}
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, UNIT_ARCS)
    assert _flows(new)[("bat|flow", "bat|state", "elec")][1] == pytest.approx(9.0, abs=1e-6)


@pytest.mark.parametrize("case, renames, match", [
    ("separator", {"bat": "B|x"}, "'|'"),
    ("spaces", {"bat": " bat2"}, "surrounding spaces"),
    ("empty", {"bat": ""}, "not empty"),
    ("unknown", {"nope": "x"}, "no storage of this name"),
    ("taken", {"bat": "elec_store"}, "storage elec_store exists"),
    ("internal_taken", {"bat": "z"}, r"z\|state"),
    ("not_converted", {"elec_store": "es2"}, "storage elec_store is not converted"),
])
def test_a_rename_that_is_not_valid_is_an_error(tmp_path_factory, case, renames, match) -> None:
    """A name with the separator, surrounding spaces or none at all, an unknown storage, a name another storage
    has, a name whose internal names a node has: a ValueError, and no copy."""
    path, _scenarios = _make(tmp_path_factory, f"x_ren_{case}", _base(**R1_BASE),
                             _with(_rt_twin(), [["storage", "elec_store", None], ["node", "z|state", None]]))
    from flextool.update_flextool.flatten_storages import flatten_database

    out = path.with_name(path.stem + "_flattened.sqlite")
    with pytest.raises(ValueError, match=match):
        flatten_database(path, out, storages=["bat"], renames=renames)
    assert not out.exists()


def test_report_notes_penalties_carried_over_from_the_node(tmp_path_factory) -> None:
    """R5's twin: bat has inflow and the node's penalty_up default 10 000 is written on the storage (whose default is
    10 000 too: no note), and its penalty_down 1 (the storage default 0): a note names it."""
    result, _old, _new = _twin_case(tmp_path_factory, "r5", "f_r5_penalty", _rt_expected("r5"), RT_NAMES)
    notes = " ".join(result.converted["bat"].notes)
    assert "penalty_down 1 carried over from node bat" in notes
    assert "penalty_up" not in notes


# ── the flow parts' capacity coefficients and investment limits ──────────────────────────────────────────────────
#
# A part's capacity coefficients (in service, invested, retired) are the built-in storage's flow / charge / discharge
# capacity coefficients: the storage view writes them back to the same part.  A part's investment limits count its
# flow capacity [MW], the storage's limits of the same name its energy [MWh]: a limit the part's invest_method reads
# stops the conversion, one it does not read was ignored by the old model and is not carried.


def _constraint(name: str, sense: str, constant: float):
    return ([["constraint", name, None]],
            [["constraint", name, "sense", b64(sense, "str")], ["constraint", name, "constant", b64(constant, "float")]])


def _plus(part, *more):
    for extra in more:
        part = (part[0] + extra[0], part[1] + extra[1])
    return part


def test_a_flow_limit_the_old_model_ignores_does_not_stop_the_conversion(tmp_path_factory) -> None:
    """R1's twin with the connection's invest_max_period 5 under its invest_method not_allowed (the default, as the
    storage's): the engine reads invest_max_period only under a period method, so the old model ignores it.  It
    converts; nothing is written as the storage's invest_max_period (that one would limit its energy); the report
    names the value left behind."""
    path, (scenario,) = _make(tmp_path_factory, "f_lim_ignored", _base(**R1_BASE),
                              _rt_twin(connection={"invest_max_period": 5.0}))
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    assert "invest_max_period" not in {param for param, _alt in _written(out)}
    assert "connection link: invest_max_period is not carried" in " ".join(result.converted["bat"].notes)
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, RT_NAMES)


@pytest.mark.parametrize("method, limit, value", [
    ("invest_period", "invest_max_period", 5.0),
    ("invest_period", "invest_min_period", 1.0),
    ("cumulative_limits", "cumulative_max_capacity", 50.0),
])
def test_a_flow_limit_that_acts_stops_the_conversion(tmp_path_factory, method, limit, value) -> None:
    """The same limit under a method that reads it limits the flow capacity: a built-in storage's flow capacity has no
    limits of its own, so the storage is left alone, and the reason says why."""
    invest = dict(invest_method=method, lifetime_technical=20.0)
    part = _rt_twin(**invest, invest_cost_energy=1.0, connection={limit: value, "invest_cost": 1.0, **invest})
    path, _scenarios = _make(tmp_path_factory, f"x_lim_{method}_{limit}", _base(**R1_BASE), part)
    _out, result = _flatten(path)
    assert not result.converted
    reasons = " ".join(result.refused["bat"])
    assert f"connection link limits its flow capacity with {limit}" in reasons, reasons
    assert "energy" in reasons


def test_connection_capacity_coefficients_become_the_flow_coefficients(tmp_path_factory) -> None:
    """R1's twin with the connection's constraint_capacity_coeff {cap: 1} in constraint cap (less_than 100): the
    storage gets constraint_flow_capacity_coeff {cap: 1}, the row is the same (22.5 <= 100), the model too."""
    part = _plus(_rt_twin(connection={"constraint_capacity_coeff": _tie_map(cap=1.0)}),
                 _constraint("cap", "less_than", 100.0))
    path, (scenario,) = _make(tmp_path_factory, "f_cap_coeff", _base(**R1_BASE), part)
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    written = _written(out)
    assert written[("constraint_flow_capacity_coeff", "f_cap_coeff")] == [["cap", 1.0]]
    assert ("cap",) in _entities(out, "constraint")
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, RT_NAMES)


def test_unit_capacity_coefficients_add_up_to_the_flow_coefficients(tmp_path_factory) -> None:
    """The units of one size with constraint_capacity_coeff {cap: 1} on each (cap less_than 100: 22.5 + 22.5 = 45 <=
    100) and dis's constraint_retired_capacity_coeff {ret: 1} (ret less_than 0: nothing retires): one flow capacity
    counts both, so the storage gets constraint_flow_capacity_coeff {cap: 2} (2 x 22.5 = 45, the same row) and
    constraint_flow_retired_capacity_coeff {ret: 1}."""
    part = _plus(_units(storage_state_start=0.0),
                 ([], [["unit", "chg", "constraint_capacity_coeff", _tie_map(cap=1.0)],
                       ["unit", "dis", "constraint_capacity_coeff", _tie_map(cap=1.0)],
                       ["unit", "dis", "constraint_retired_capacity_coeff", _tie_map(ret=1.0)]]),
                 _constraint("cap", "less_than", 100.0), _constraint("ret", "less_than", 0.0))
    path, (scenario,) = _make(tmp_path_factory, "f_unit_coeff", _base(**R1_BASE), part)
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    written = _written(out)
    assert written[("constraint_flow_capacity_coeff", "f_unit_coeff")] == [["cap", 2.0]]
    assert written[("constraint_flow_retired_capacity_coeff", "f_unit_coeff")] == [["ret", 1.0]]
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    _assert_same_model(old, new, UNIT_ARCS)


def test_a_tied_connection_keeps_its_other_invested_coefficients(tmp_path_factory) -> None:
    """The round_trip tie case (R3, h 0.5) with the connection's invested map {tie: 1, cap_inv: 1} and cap_inv
    less_than 15: the tie becomes tie_by_unit_size, the cap_inv entry constraint_flow_invested_capacity_coeff
    {cap_inv: 1}.  The cap binds: F = 15 MW, so E = 15 / 0.5 = 30 MWh (below the 44.44 the load could use)."""
    from tests.model.test_round_trip_storage import R3_BASE, _capacity

    part = _rt_tied()
    part = (part[0], [v if not (v[:3] == ["connection", "link", "constraint_invested_capacity_coeff"])
                      else [*v[:3], _tie_map(tie=1.0, cap_inv=1.0)] for v in part[1]])
    part = _plus(part, _constraint("cap_inv", "less_than", 15.0))
    path, (scenario,) = _make(tmp_path_factory, "f_tie_extra", _base(**R3_BASE), part)
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    written = _written(out)
    assert written[("tie_energy_power_ratio_method", "f_tie_extra")] == "tie_by_unit_size"
    assert written[("constraint_flow_invested_capacity_coeff", "f_tie_extra")] == [["cap_inv", 1.0]]
    assert ("cap_inv",) in _entities(out, "constraint") and ("tie",) not in _entities(out, "constraint")
    # the cap leaves the cheap hours with spare capacity, so the dispatch has ties: the objective and the
    # investments are compared, not the flows
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    assert _obj(new) == pytest.approx(_obj(old), rel=1e-9)
    assert _capacity(old, "v_invest_p", "p", "link", 100.0) == pytest.approx(15.0, rel=1e-6)
    assert _capacity(old, "v_invest_n", "n", "bat", 100.0) == pytest.approx(30.0, rel=1e-6)
    assert _capacity(new, "v_invest_p", "p", "bat|flow", 50.0) == pytest.approx(15.0, rel=1e-6)
    assert _capacity(new, "v_invest_n", "n", "bat|state", 100.0) == pytest.approx(30.0, rel=1e-6)


# ── a tied part's investment limit becomes an energy limit ───────────────────────────────────────────────────────
#
# The round_trip tie case (R3: the load could use E 44.44 MWh, F = 0.5 x E by the tie constraint).  The connection's
# limit F_lim on its flow investment is the energy limit F_lim / 0.5 = 2 x F_lim; with the storage's own limit the
# tighter one acts (a maximum: the smaller, a minimum: the larger).


def _period_map(value: float) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [["p2020", value]]}, "map")


def _tied_with_limits(method: str, limit: str, flow_value, own_value):
    part = _with_invest_method(_rt_tied(), method)
    rows = [["connection", "link", limit, flow_value if isinstance(flow_value, list) else b64_auto(flow_value)]]
    if own_value is not None:
        rows.append(["storage", "bat", limit, own_value if isinstance(own_value, list) else b64_auto(own_value)])
    return part[0], part[1] + rows


@pytest.mark.parametrize("case, method, limit, flow_value, own_value, written, energy", [
    # (the storage always has its own value: a maximum its invest_method reads and lacks is an input error)
    # F <= 15 -> E <= 30 binds (below 44.44 and the own 1000): E 30, F 15
    ("flow_tighter", "invest_period", "invest_max_period", 15.0, 1000.0, 30.0, 30.0),
    # own E <= 20 is tighter than 30: E 20, F 10
    ("own_tighter", "invest_period", "invest_max_period", 15.0, 20.0, 20.0, 20.0),
    # a total over the solve, the same arithmetic
    ("total", "invest_total", "invest_max_total", 15.0, 1000.0, 30.0, 30.0),
    # a minimum: F >= 25 -> E >= 50 (above 44.44 and the own 0) binds: E 50, F 25
    ("minimum", "invest_period", "invest_min_period", 25.0, 0.0, 50.0, 50.0),
    # period maps of 500 000 on both: min(500 000, 1 000 000) per period; no limit binds, E 44.44
    ("period_maps", "invest_period", "invest_max_period", _period_map(5e5), _period_map(5e5), [["p2020", 5e5]],
     400.0 / 9.0),
])
def test_a_tied_flow_limit_becomes_an_energy_limit(tmp_path_factory, case, method, limit, flow_value, own_value,
                                                    written, energy) -> None:
    from tests.model.test_round_trip_storage import R3_BASE, _capacity

    name = f"f_tlim_{case}"
    part = _tied_with_limits(method, limit, flow_value, own_value)
    if limit == "invest_min_period":
        # an invest_period part has its maximum too (1000 on both: min(1000, 2000) = 1000 MWh, no bind)
        part = (part[0], part[1] + [[cls, n, "invest_max_period", b64_auto(1000.0)]
                                    for cls, n in (("connection", "link"), ("storage", "bat"))])
    path, (scenario,) = _make(tmp_path_factory, name, _base(**R3_BASE), part)
    out, result = _flatten(path)
    assert list(result.converted) == ["bat"], result.report_text()
    got = _written(out)[(limit, name)]
    assert got == (pytest.approx(written, rel=1e-12) if isinstance(written, float) else written)
    assert any(limit in n and "tie ratio" in n for n in result.converted["bat"].notes)
    old, new = _solve(tmp_path_factory, path, scenario), _solve(tmp_path_factory, out, scenario)
    assert _obj(new) == pytest.approx(_obj(old), rel=1e-9)
    for step, (proc, state, flow_size) in ((old, ("link", "bat", 100.0)), (new, ("bat|flow", "bat|state", 50.0))):
        assert _capacity(step, "v_invest_n", "n", state, 100.0) == pytest.approx(energy, rel=1e-6)
        assert _capacity(step, "v_invest_p", "p", proc, flow_size) == pytest.approx(energy / 2.0, rel=1e-6)


def test_a_tied_flow_limit_and_the_own_limit_in_different_alternatives_is_named(tmp_path_factory) -> None:
    """The storage's own invest_max_period 20 and the connection's inf (no limit) in the base alternative, the
    connection's 15 in the stacked x_tsplit_b: the old model limits the energy to min(20, 30) = 20 there, but
    x_tsplit_b's written 30 would win over the base's 20.  Refused, the scenario named."""
    from tests.model.test_round_trip_storage import R3_BASE

    part = _tied_with_limits("invest_period", "invest_max_period", float("inf"), 20.0)
    path, _scenarios = _make(tmp_path_factory, "x_tsplit", _base(**R3_BASE), part,
                             alts=(("x_tsplit_b", [["connection", "link", "invest_max_period", b64_auto(15.0)]]),))
    _out, result = _flatten(path)
    assert not result.converted
    reasons = " ".join(result.refused["bat"])
    assert "invest_max_period would be 30 where the old model limits the energy to 20" in reasons, reasons
    assert "x_tsplit_b_test" in reasons


@pytest.mark.parametrize("own", [None, b64({"index_type": "str", "index_name": "period", "data": []}, "map")],
                         ids=["none", "empty_map"])
def test_a_storage_without_the_maximum_its_method_reads_is_not_converted(tmp_path_factory, own) -> None:
    """The tied case with invest_period on the storage and the connection and only the connection's
    invest_max_period 15: the storage's missing invest_max_period (or an empty map, which cancels a value) is an input
    error of the old model, so the conversion does not turn it into a valid storage with the energy limit 30.
    Refused, the reason names it."""
    from tests.model.test_round_trip_storage import R3_BASE

    path, _scenarios = _make(tmp_path_factory, f"x_tlim_missing_{own is None}", _base(**R3_BASE),
                             _tied_with_limits("invest_period", "invest_max_period", 15.0, own))
    _out, result = _flatten(path)
    assert not result.converted
    reasons = " ".join(result.refused["bat"])
    assert "storage bat has invest_method invest_period but no invest_max_period (an input error" in reasons, reasons
