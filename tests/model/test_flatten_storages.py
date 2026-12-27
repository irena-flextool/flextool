"""The storage flattening tool (``flextool-flatten-storages``, ``specs/release_4.8.0/st6/spec.md``,
``specs/release_4.8.0/storage_flow_only/spec.md``): an old ``node_is_the_storage`` storage on node ``bat`` with a
connection, or with a charging and / or a discharging unit of one flow capacity, to ``elec`` becomes a built-in
storage on ``elec``, and the model stays the same.

The connection cases are twins of ``tests/model/test_round_trip_storage.py``: the old pattern is that module's twin
builder, and the values the tool must write are the parameters that module gives its built-in storage for the same
hand-derived case (the hand values are in that module).  The unit cases are derived here.

The cases stand side by side in one database, each a system of its own: every name of case ``c`` ends with ``_c``
(node ``bat_c`` and ``link_c`` or the units ``chg_c`` / ``dis_c``, on ``elec_c``).  :data:`CASES` convert, in one call of
the tool (``storages`` names them, so the storages of ``tests.json`` itself are left alone), and the old and the converted
database are solved once each: the objectives agree to 1e-9 relative, the flows of every case to 1e-7 (the old part's
arcs against the internal ones) and the investments.  :data:`KEPT` are left alone, each for its reason.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from spinedb_api import Map, from_database

from tests.db_utils import named_apart, new_db
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import BASE_FIXTURE_JSON, add_override_alternative, b64, inactive, run, utf8
from tests.model import test_round_trip_storage as rt
from tests.model.test_round_trip_storage import ETA, R3_BASE, _base, _capacity, _flows, _obj, _tmap
from tests.model.test_storage_reserves import _group, _inactive_provider, _join, _provider, _reserve, _shortfall

pytestmark = pytest.mark.solver


def _units(*, energy: float = 100.0, size: float = 22.5, count: float | None = 1.0, eta=ETA, eta_d=None,
           size_d: float | None = None, charge: bool = True, discharge: bool = True, unit: dict | None = None,
           node: dict | None = None, **storage):
    """``(entities, values)`` of an old storage: a ``node_is_the_storage`` storage on node ``bat``, unit ``chg``
    (elec -> bat) and unit ``dis`` (bat -> elec), each with efficiency *eta* (``dis`` *eta_d* when given) and unit size
    *size* (``dis`` *size_d* when given); *charge* / *discharge* False leaves the unit out.  *unit* values go on both
    units; *count* None: no existing."""
    from tests.db_utils import storage_rows

    ents, vals = storage_rows("bat", unit_size_energy=energy, number_of_existing_storages=count, pack=b64,
                              described=True, storage_start_end_method="fix_start", **storage)
    entities = [["node", "bat", None], *ents]
    node_raw = {"node_type": "balance", "penalty_method": "off", **(node or {})}
    values = [*(["node", "bat", k, v if isinstance(v, list) else b64(v)] for k, v in node_raw.items()), *vals]
    for name, given, efficiency, unit_size, source, sink in (
            ("chg", charge, eta, size, "elec", "bat"),
            ("dis", discharge, eta if eta_d is None else eta_d, size if size_d is None else size_d, "bat", "elec")):
        if not given:
            continue
        entities += [["unit", name, None], ["unit__inputNode", [name, source], None],
                     ["unit__outputNode", [name, sink], None]]
        raw = {"efficiency": efficiency, "virtual_unitsize": unit_size,
               **({"existing": count} if count is not None else {}), **(unit or {})}
        values += [["unit", name, k, v if isinstance(v, list) else b64(v)] for k, v in raw.items()]
    return entities, values


# ── the cases side by side ───────────────────────────────────────────────────────────────────────────────────────

#: 8 steps, investments in p2020: the solve of every case.  A case of fewer steps has no demand after them.
_SOLVE = [row for row in _base(**R3_BASE)[1] if row[0] in ("timeset", "solve")]


def _side_by_side(cases: dict[str, tuple]) -> tuple[list, list]:
    entities, values = [], list(_SOLVE)
    for case, (base, part, *_rest) in cases.items():
        named = named_apart(f"_{case}", base[0] + part[0],
                            [v for v in base[1] if v[0] not in ("timeset", "solve")] + part[1])
        entities += named[0]
        values += named[1]
    return entities, values


def _database(tmp_path_factory, alternatives: dict[str, tuple[list, list]]) -> Path:
    """tests.json and *alternatives* ``{name: (entities, values)}``, each stacked on the ones before it (the scenario
    ``<name>_test`` ends with it).  Node ``z|state`` is in no scenario."""
    data = json.loads(Path(BASE_FIXTURE_JSON).read_text(encoding="utf-8"))
    data["entities"].append(["node", "z|state", None])
    chain = ["init"]
    for alt, (entities, values) in alternatives.items():
        add_override_alternative(data, alt, values, list(chain), entities)
        chain.append(alt)
    path = tmp_path_factory.mktemp("flatten_db") / "old.sqlite"
    new_db(path, data)
    return path


def _flatten(path: Path, cases, **kwargs):
    from flextool.update_flextool.flatten_storages import flatten_database

    out = path.with_name(path.stem + "_flattened.sqlite")
    return out, flatten_database(path, out, storages=[f"bat_{case}" for case in cases], **kwargs)


def _plain(x):
    if isinstance(x, Map):
        return [[str(i), _plain(v)] for i, v in zip(x.indexes, x.values)]
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def _unpack(packed: list):
    return _plain(from_database(base64.b64decode(packed[0]), packed[1]))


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


def _with_invest_method(part, method: str):
    """*part* with ``invest_method`` *method* on the storage and the connection."""
    rows = [v if not (v[1] in ("bat", "link") and v[2] == "invest_method") else [*v[:3], b64(method, "str")]
            for v in part[1]]
    return part[0], rows


def _with(part, entities=(), values=()):
    return part[0] + [list(e) for e in entities], part[1] + [list(v) for v in values]


def _drop(part, cls: str, name: str, param: str):
    return part[0], [v for v in part[1] if not (v[0] == cls and v[1] == name and v[2] == param)]


def _constraint(name: str, sense: str, constant: float):
    return ([["constraint", name, None]],
            [["constraint", name, "sense", b64(sense, "str")], ["constraint", name, "constant", b64(constant, "float")]])


def _period_map(value: float) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [["p2020", value]]}, "map")


def _tied_with_limits(method: str, limit: str, flow_value, own_value):
    part = _with_invest_method(_rt_tied(), method)
    rows = [["connection", "link", limit, flow_value if isinstance(flow_value, list) else b64(flow_value)]]
    if own_value is not None:
        rows.append(["storage", "bat", limit, own_value if isinstance(own_value, list) else b64(own_value)])
    return part[0], part[1] + rows




# ── the storages that convert ────────────────────────────────────────────────────────────────────────────────────


def _connection_twin(**kwargs):
    """The old pattern of R1 (100 MWh, 22.5 MW, empty at the start) with a connection."""
    return rt._twin(**{"energy": 100.0, "flow": 22.5, "storage_state_start": 0.0, **kwargs})


def _with_reserve(provider):
    """Half full, its discharge costs 1, and the connection gives an upward reserve to a reservation of 20 at elec."""
    return _join(_connection_twin(storage_state_start=0.5, connection=dict(other_operational_cost=1.0)),
                 _group(reservation=20.0), provider("reserve__upDown__connection__node", "link", max_share=1.0))


def _with_flow_group(part, *members: tuple[str, str, str]):
    """*part* and flow group fg (max_instant_flow 9) with *members* ``(class, connection or unit, node)``."""
    return _with(part, [["flowGroup", "fg", None], *([cls, ["fg", *ends], None] for cls, *ends in members)],
                 [["flowGroup", "fg", "max_instant_flow", b64(9.0)]])


def _with_capacity_coeffs(part, *coeffs: tuple[str, str, str, dict]):
    """*part* with *coeffs* ``(class, entity, parameter, {constraint: coefficient})``, constraint cap less_than 100 and
    ret less_than 0."""
    return _join(part, ([], [[cls, name, param, _tie_map(**table)] for cls, name, param, table in coeffs]),
                 _constraint("cap", "less_than", 100.0), _constraint("ret", "less_than", 0.0))


def _tied_with_a_cap():
    """The tie case whose connection counts in cap_inv (less_than 15) as well."""
    entities, values = _rt_tied()
    return _join((entities, [v if v[:3] != ["connection", "link", "constraint_invested_capacity_coeff"]
                             else [*v[:3], _tie_map(tie=1.0, cap_inv=1.0)] for v in values]),
                 _constraint("cap_inv", "less_than", 15.0))


R1, R3 = _base(**rt.R1_BASE), _base(**R3_BASE)

# A tied part's investment limit becomes an energy limit.  The tie case (R3: the load could use E 44.44 MWh, F = 0.5 x E by
# the tie constraint): the connection's limit F_lim on its flow investment is the energy limit F_lim / 0.5 = 2 x F_lim;
# with the storage's own limit the tighter one acts (a maximum: the smaller, a minimum: the larger).
# case -> (invest_method, limit, the connection's value, the storage's own, written, the energy invested)
# (the storage always has its own value: a maximum its invest_method reads and lacks is an input error)
FLOW_LIMITS = {
    # F <= 15 -> E <= 30 binds (below 44.44 and the own 1000): E 30, F 15
    "flow_tighter": ("invest_period", "invest_max_period", 15.0, 1000.0, 30.0, 30.0),
    # own E <= 20 is tighter than 30: E 20, F 10
    "own_tighter": ("invest_period", "invest_max_period", 15.0, 20.0, 20.0, 20.0),
    # a total over the solve, the same arithmetic
    "total": ("invest_total", "invest_max_total", 15.0, 1000.0, 30.0, 30.0),
    # a minimum: F >= 25 -> E >= 50 (above 44.44 and the own 0) binds: E 50, F 25
    "minimum": ("invest_period", "invest_min_period", 25.0, 0.0, 50.0, 50.0),
    # period maps of 500 000 on both: min(500 000, 1 000 000) per period; no limit binds, E 44.44
    "period_maps": ("invest_period", "invest_max_period", _period_map(5e5), _period_map(5e5), [["p2020", 5e5]],
                    400.0 / 9.0),
}
#: The maximum that an invest_period part has beside its minimum (1000 on both: min(1000, 2000) = 1000 MWh, no bind).
_MAXIMA = [[cls, name, "invest_max_period", b64(1000.0)] for cls, name in (("connection", "link"), ("storage", "bat"))]

#: case -> (the system around elec, the old storage).  R1's load (:mod:`test_round_trip_storage`): t1 22.5 into bat,
#: drawing 25 from cheap at 10; t2 the 22.5 stored give 20.25 at elec, whose demand is 80; the rest from peak at 100.
CASES = {
    **{case: (base, rt._twin_parts(twin)) for case, (base, _built_in, twin) in rt.TWINS.items()},
    "lossless": (R1, _connection_twin(transfer="no_losses_no_variable_cost")),
    "priced": (R1, _connection_twin(transfer="variable_cost_only", connection={"other_operational_cost": 2.0})),
    "low": (R1, _connection_twin()), "cancelled": (R1, _connection_twin()), "away": (R1, _connection_twin()),
    "renamed": (R1, _connection_twin()),
    "unused_cost": (R1, _connection_twin(transfer="no_losses_no_variable_cost",
                                         connection={"other_operational_cost": 2.0})),
    "no_inflow": (R1, _connection_twin(node={"inflow": _tmap([10.0, 10.0]), "inflow_method": "no_inflow"})),
    "unread_limit": (R1, _connection_twin(connection={"invest_max_period": 5.0})),
    "reserve": (R1, _with_reserve(_provider)), "reserve_off": (R1, _with_reserve(_inactive_provider)),
    "flow_group": (R1, _with_flow_group(_connection_twin(), ("flowGroup__connection__node", "link", "elec"))),
    "capacity_coeff": (R1, _with_capacity_coeffs(_connection_twin(), (
        "connection", "link", "constraint_capacity_coeff", {"cap": 1.0}))),
    "tied": (R3, _rt_tied()),
    "tied_capped": (R3, _tied_with_a_cap()),
    **{case: (R3, _with(_tied_with_limits(*spec[:4]), values=_MAXIMA if "min" in spec[1] else ()))
       for case, spec in FLOW_LIMITS.items()},
    # units of one flow capacity: a charging and a discharging unit of the same size (22.5) and efficiency (0.9) are a
    # round trip of 0.81, both directions at once as the two units
    "units": (R1, _units(storage_state_start=0.0)),
    "units_default": (R1, _drop(_drop(_units(storage_state_start=0.0), "unit", "chg", "efficiency"),
                                "unit", "dis", "efficiency")),
    "units_flow_group": (R1, _with_flow_group(_units(storage_state_start=0.0), *(
        ("flowGroup__unit__node", unit, "elec") for unit in ("chg", "dis")))),
    "units_capacity_coeff": (R1, _with_capacity_coeffs(
        _units(storage_state_start=0.0), ("unit", "chg", "constraint_capacity_coeff", {"cap": 1.0}),
        ("unit", "dis", "constraint_capacity_coeff", {"cap": 1.0}),
        ("unit", "dis", "constraint_retired_capacity_coeff", {"ret": 1.0}))),
    "units_tied": (R3, _units_tied()),
    # one discharging unit (efficiency 0.9, 200 MW) from a full bat (100 MWh), elec -200 in one step
    "one_unit": (_base(1, [-200.0]), _units(size=200.0, charge=False, storage_state_start=1.0)),
}
UNIT_CASES = [case for case in CASES if "unit" in case]
#: Solved on their own: a mixed-integer solve may stop within its gap, which grows with the costs of the other cases.
INTEGER = ["r1_exclusive", "r2_exclusive"]

# The alternative ``later``, stacked on the cases' own; the solved scenario ends with it.  low: the connection's efficiency
# is 0.8.  cancelled: ``existing`` and ``number_of_existing_storages`` are null, so neither the connection nor the storage has
# a capacity.  away: bat is off and a built-in storage B2 is on elec; were both active in a scenario, B2 would block bat.
OFF = ["away"]
_LATER = (
    [["storage", "B2_away", None], ["storage__node", ["B2_away", "elec_away"], None]],
    [["connection", "link_low", "efficiency", b64(0.8)],
     ["connection", "link_cancelled", "existing", b64(None, None)],
     ["storage", "bat_cancelled", "number_of_existing_storages", b64(None, None)],
     *([*row[:1], f"{row[1]}_{case}", *row[2:]] for case in (*OFF, *INTEGER)
       for row in (inactive("storage", "bat"), inactive("node", "bat"), inactive("connection", "link"))),
     *(["storage", "B2_away", name, b64(value)] for name, value in (
         ("storage_method", "round_trip_combined_limit"), ("unit_size_energy", 10.0), ("unit_size_flow", 1.0)))])


def _last(tmp_path_factory, path: Path, scenario: str):
    (step,) = run(tmp_path_factory, f"sqlite:///{path.as_posix()}", scenario).values()
    return step


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    """The tool on :data:`CASES`, with ``--rename bat_renamed=bat_new``."""
    path = _database(tmp_path_factory, {"cases": _side_by_side(CASES), "later": _LATER})
    out, result = _flatten(path, CASES, renames={"bat_renamed": "bat_new"})
    assert not result.refused and list(result.converted) == [f"bat_{case}" for case in CASES], result.report_text()
    return SimpleNamespace(old=path, new=out, result=result)


@pytest.fixture(scope="module")
def solved(tmp_path_factory, flat):
    """The scenario ``later_test`` solved in the old and in the converted database."""
    return tuple(_last(tmp_path_factory, path, "later_test") for path in (flat.old, flat.new))


def _in_database(path: Path, read):
    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        return read(db)


@pytest.fixture(scope="module")
def written(flat) -> dict:
    """``{(class, byname): {(parameter, alternative): value}}`` of the converted database."""
    out: dict = collections.defaultdict(dict)

    def read(db):
        for pv in db.find_parameter_values():
            out[(pv["entity_class_name"], tuple(pv["entity_byname"]))][
                (pv["parameter_definition_name"], pv["alternative_name"])] = _plain(pv["parsed_value"])

    _in_database(flat.new, read)
    return dict(out)


@pytest.fixture(scope="module")
def entities(flat) -> set[tuple[str, tuple]]:
    return _in_database(flat.new, lambda db: {(e["entity_class_name"], tuple(e["entity_byname"]))
                                              for e in db.find_entities()})


def _of(written: dict, case: str) -> dict[str, object]:
    """What the converted storage of *case* has in the cases' own alternative."""
    return {param: value for (param, alt), value in written[("storage", (f"bat_{case}",))].items() if alt == "cases"}


def _process(case: str, end: str = "flow") -> str:
    return f"{'bat_new' if case == 'renamed' else f'bat_{case}'}|{end}"


def _case_flows(step, case: str) -> dict[tuple[str, str, str], list[float]]:
    """The flows of the system of *case*, a converted storage's arcs under the names of the old parts."""
    old = {_process(case): f"link_{case}", _process(case, "state"): f"bat_{case}"}
    elec, bat, state = f"elec_{case}", f"bat_{case}", _process(case, "state")
    arcs = {(_process(case), elec, state): (f"chg_{case}", elec, bat),
            (_process(case), state, elec): (f"dis_{case}", bat, elec)} if case in UNIT_CASES else {}
    names = {f"{name}_{case}" for name in ("elec", "bat")} | set(old)
    return {arcs.get(key, tuple(old.get(x, x) for x in key)): values
            for key, values in _flows(step).items() if names & set(key)}


def _discharge(flows: dict, case: str) -> list[float]:
    """MW at elec per step."""
    process = f"dis_{case}" if case in UNIT_CASES else f"link_{case}"
    return flows[(process, f"bat_{case}", f"elec_{case}")]


# ── the converted model is the old one ───────────────────────────────────────────────────────────────────────────

#: Their flow capacity is more than the load needs, so it is free in which cheap hours they charge: the sums of the
#: flows are compared.
SPARE = ["tied", "units_tied", "tied_capped", *FLOW_LIMITS]


def _assert_same_model(old, new, cases) -> None:
    assert _obj(new) == pytest.approx(_obj(old), rel=1e-9)
    for case in cases:
        before, after = _case_flows(old, case), _case_flows(new, case)
        assert {f"bat_{case}", f"elec_{case}"} <= {name for arc in before for name in arc}
        for arc in before.keys() | after.keys():
            pair = [flows.get(arc, [0.0] * 8) for flows in (after, before)]
            if case in SPARE:
                pair = [[sum(values)] for values in pair]
            assert pair[0] == pytest.approx(pair[1], abs=1e-7), arc


def test_the_converted_model_is_the_old_one(solved) -> None:
    _assert_same_model(*solved, [case for case in CASES if case not in (*INTEGER, *OFF)])


def test_the_converted_integer_model_is_the_old_one(tmp_path_factory) -> None:
    path = _database(tmp_path_factory, {"cases": _side_by_side({case: CASES[case] for case in INTEGER})})
    out, _result = _flatten(path, INTEGER)
    old, new = (_last(tmp_path_factory, database, "cases_test") for database in (path, out))
    _assert_same_model(old, new, INTEGER)
    assert _discharge(_case_flows(new, "r1_exclusive"), "r1_exclusive")[1] == pytest.approx(20.25, abs=1e-6)


#: case -> (cheap's MW in t1, peak's in t2), the costs at 10 and 100.  R1 with an efficiency of 0.9 each way: 25 and 80 -
#: 20.25 = 59.75.  Without losses: 22.5 and 57.5.  At 0.8 (low): 22.5 / 0.8 = 28.125 and 80 - 18 = 62.  Without a storage: 0
#: and 80.  A flow group with at most 9 at elec: 9 / 0.9 = 10 stored, 11.11 drawn, and 71.  With the reserve (bat half
#: full): the connection keeps 20 of its 22.5 free, so it gives 2.5; without it, 22.5.
_R1_SUPPLY = (25.0, 59.75)
SUPPLY = {**{case: _R1_SUPPLY for case in ("r1_simultaneous", "r6_both", "priced", "renamed", "no_inflow", "unread_limit",
                                           "capacity_coeff", "units", "units_capacity_coeff")},
          **{case: (22.5, 57.5) for case in ("lossless", "unused_cost", "units_default")},
          **{case: (100.0 / 9.0, 71.0) for case in ("flow_group", "units_flow_group")},
          "low": (28.125, 62.0), "cancelled": (0.0, 80.0), "reserve": (0.0, 77.5), "reserve_off": (0.0, 57.5)}


@pytest.mark.parametrize("case", list(SUPPLY))
def test_the_converted_storage_replaces_the_expected_supply(solved, case) -> None:
    flows = _case_flows(solved[1], case)
    cheap, peak = (flows[(f"{unit}_{case}", f"{unit}_{case}", f"elec_{case}")] for unit in ("cheap", "peak"))
    assert (cheap[0], peak[1]) == pytest.approx(SUPPLY[case], abs=1e-6)
    assert sum(cheap[1:]) + peak[0] + sum(peak[2:]) == pytest.approx(0.0, abs=1e-6)


def _decided(step, var: str, name: str) -> float:
    """MW or MWh of *name* that *var* invests or retires."""
    sizes = step.flex_data.p_unitsize if var.endswith("_p") else step.flex_data.p_state_unitsize
    axis = var[-1]
    (size,) = utf8(sizes.frame).filter(pl.col(axis) == name)["value"].to_list()
    return _capacity(step, var, axis, name, size)


#: case -> (MWh of energy, MW of flow) invested: R3's need, 44.44 and 11.11, each part on its own; tied, F = 0.5 x E.
#: tied_capped: cap_inv binds, F = 15 and E = 30 (below the 44.44 that the load could use).
INVESTED = {"r3_separate": (400.0 / 9.0, 100.0 / 9.0), "tied": (400.0 / 9.0, 200.0 / 9.0),
            "units_tied": (400.0 / 9.0, 200.0 / 9.0), "tied_capped": (30.0, 15.0),
            **{case: (spec[5], spec[5] / 2.0) for case, spec in FLOW_LIMITS.items()}}


@pytest.mark.parametrize("case", list(INVESTED))
def test_both_models_invest_the_same(solved, case) -> None:
    old, new = solved
    for step, energy, flows in ((old, f"bat_{case}", ([f"chg_{case}", f"dis_{case}"] if case in UNIT_CASES
                                                      else [f"link_{case}"])),
                                (new, _process(case, "state"), [_process(case)])):
        found = [_decided(step, "v_invest_n", energy), *(_decided(step, "v_invest_p", p) for p in flows)]
        assert found == pytest.approx([INVESTED[case][0], *[INVESTED[case][1]] * len(flows)], rel=1e-6)


def test_both_models_retire_the_same(solved) -> None:
    """R4: 100 MWh and 100 MW exist and cost 1 a year each; the load needs 44.44 and 11.11."""
    old, new = solved
    for step, energy, flow in ((old, "bat_r4_separate", "link_r4_separate"),
                               (new, "bat_r4_separate|state", "bat_r4_separate|flow")):
        assert _decided(step, "v_divest_n", energy) == pytest.approx(100.0 - 400.0 / 9.0, rel=1e-6)
        assert _decided(step, "v_divest_p", flow) == pytest.approx(100.0 - 100.0 / 9.0, rel=1e-6)


# ── what the tool writes ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", list(rt.TWINS))
def test_round_trip_twins_become_the_built_in_storage(written, entities, case) -> None:
    """The converted storage has every parameter of the built-in storage of the case and no other.  That the two give
    the model of the old pattern is ``test_round_trip_storage``'s test on the same cases."""
    assert ("node", (f"bat_{case}",)) not in entities
    assert ("storage__node", (f"bat_{case}", f"elec_{case}")) in entities
    built_in = {"storage_state_start": 0.0, **rt.TWINS[case][1]}
    expected = {name: _unpack(value) for cls, _storage, name, value in rt._round_trip(**built_in)[1]
                if cls == "storage"}
    if case == "r3_separate":   # the old pattern says that there is none, the built-in case leaves it out: the default
        expected["number_of_existing_storages"] = 0.0
    assert _of(written, case) == {name: pytest.approx(v, rel=1e-15) if isinstance(v, float) else v
                                  for name, v in expected.items()}


#: case -> what the storage gets.  An efficiency of eta each way is a round trip of eta²; a one-way storage keeps its
#: one-way efficiency.  Tied: tie_by_unit_size with unit_size_flow = 0.5 x 100; the units' invest costs of 1 per kW each are
#: paid for the same capacity, so 2.
WRITTEN = {
    "lossless": {"storage_method": "round_trip_simultaneous_allowed", "efficiency": 1.0},
    "priced": {"storage_method": "round_trip_simultaneous_allowed", "efficiency": ETA * ETA,
               "other_operational_cost": 2.0, "other_operational_cost_method": "both_directions"},
    "units": {"storage_method": "round_trip_simultaneous_allowed", "efficiency": ETA * ETA, "unit_size_flow": 22.5},
    "one_unit": {"storage_method": "discharge_only", "efficiency": ETA, "unit_size_flow": 200.0},
    "tied": {"tie_energy_power_ratio_method": "tie_by_unit_size", "unit_size_flow": 50.0, "invest_cost_flow": 1.0},
    "units_tied": {"tie_energy_power_ratio_method": "tie_by_unit_size", "unit_size_flow": 50.0,
                   "invest_cost_flow": 2.0},
    # the tie is the method; the connection's other invested coefficient stays
    "tied_capped": {"tie_energy_power_ratio_method": "tie_by_unit_size",
                    "constraint_flow_invested_capacity_coeff": [["cap_inv_tied_capped", 1.0]]},
    # the part's capacity coefficients are the flow's; one flow capacity counts both units, 2 x 22.5 = 45 as before
    "capacity_coeff": {"constraint_flow_capacity_coeff": [["cap_capacity_coeff", 1.0]]},
    "units_capacity_coeff": {"constraint_flow_capacity_coeff": [["cap_units_capacity_coeff", 2.0]],
                             "constraint_flow_retired_capacity_coeff": [["ret_units_capacity_coeff", 1.0]]},
    **{case: {spec[1]: spec[4]} for case, spec in FLOW_LIMITS.items()},
}
#: case -> what it does not get: a no_losses_no_variable_cost connection does not use its cost, an inflow under
#: inflow_method no_inflow is not read, a unit without an efficiency has 1 as the storage without one; the engine reads
#: invest_max_period only under a period method, and as the storage's it would limit its energy.
UNWANTED = {"unused_cost": {"other_operational_cost", "other_operational_cost_method"}, "no_inflow": {"inflow"},
            "units_default": {"efficiency"}, "unread_limit": {"invest_max_period"},
            "tied": {"constraint_energy_invested_capacity_coeff"},
            "units_tied": {"constraint_energy_invested_capacity_coeff"}}


@pytest.mark.parametrize("case", list(WRITTEN))
def test_the_values_of_the_converted_storage(written, case) -> None:
    got = _of(written, case)
    for param, value in WRITTEN[case].items():
        assert got[param] == (pytest.approx(value, rel=1e-12) if isinstance(value, float) else value), param


@pytest.mark.parametrize("case", list(UNWANTED))
def test_values_the_old_model_ignores_or_defaults_are_not_written(written, case) -> None:
    assert not {param for param, _alt in written[("storage", (f"bat_{case}",))]} & UNWANTED[case]


def test_each_alternative_keeps_its_efficiency(written) -> None:
    values = written[("storage", ("bat_low",))]
    assert values[("efficiency", "cases")] == pytest.approx(0.81, rel=1e-15)
    assert values[("efficiency", "later")] == pytest.approx(0.64, rel=1e-15)


def test_a_cost_of_both_directions_is_charged_on_both_arcs(solved) -> None:
    """2 CUR/MWh of the flow at each arc's end, 22.5 into the storage and 20.25 at elec: 6225 + 45 + 40.5 = 6310.5."""
    cols = lp_by_name(solved[1].flex_data)[1]

    def price(process: str, source: str, sink: str, size: float) -> float:
        return cols[f"v_flow[{process},{source},{sink},p2020,t0001]"][2] / size

    per_cur = price("cheap_priced", "cheap_priced", "elec_priced", 1000.0) / 10.0
    arcs = [("elec_priced", "bat_priced|state"), ("bat_priced|state", "elec_priced")]
    assert [price("bat_priced|flow", *arc, 22.5) / per_cur for arc in arcs] == pytest.approx([2.0, 2.0], rel=1e-9)


def test_the_old_parts_and_their_tie_constraints_are_gone(entities, flat) -> None:
    names = {byname for cls, byname in entities if cls in ("node", "unit", "connection", "constraint")}
    gone = [f"{part}_{case}" for case in CASES for part in ("bat", "link", "chg", "dis")]
    gone += [f"{name}_{case}" for name in ("tie", "storage_link", "charger_link")
             for case in ("tied", "units_tied", "tied_capped", *FLOW_LIMITS)]
    assert not {(name,) for name in gone} & names
    assert {("cap_capacity_coeff",), ("cap_inv_tied_capped",)} <= names
    assert "tie_energy_power_ratio_method" in flat.result.report_text()


def test_internal_names_are_reported(flat) -> None:
    assert flat.result.converted["bat_units"].renames == {
        "bat_units": "bat_units|state", "chg_units": "bat_units|flow", "dis_units": "bat_units|flow"}


def test_inflow_keeps_the_spill_and_reports_the_dropped_slack(flat) -> None:
    """R5's twin: bat has penalty_method regular, so it can also add energy at 10 000; the built-in storage with a
    positive inflow has only the spill (converted, the dropped side reported).  The node's penalty_up default 10 000 is
    written on the storage (whose default is 10 000 too: no note), and its penalty_down 1 (the storage default 0): a note
    names it."""
    conversion = flat.result.converted["bat_r5"]
    notes = " ".join(conversion.notes)
    assert conversion.dropped_slack == {"up"}
    assert "slack" in notes and "adds energy" in notes
    assert "penalty_down 1 carried over from node bat_r5" in notes
    assert "penalty_up" not in notes
    assert {f"  note: {note}" for note in conversion.notes} <= set(flat.result.report_text().splitlines())


def test_a_limit_left_behind_is_reported(flat) -> None:
    assert "connection link_unread_limit: invest_max_period is not carried" in " ".join(
        flat.result.converted["bat_unread_limit"].notes)


@pytest.mark.parametrize("case", list(FLOW_LIMITS))
def test_a_tied_flow_limit_is_reported_as_an_energy_limit(flat, case) -> None:
    assert any(FLOW_LIMITS[case][1] in note and "tie ratio" in note
               for note in flat.result.converted[f"bat_{case}"].notes)


@pytest.mark.parametrize("case, held", [("reserve", 20.0), ("reserve_off", 0.0)])
def test_a_connection_reserve_becomes_the_storage_reserve(solved, written, entities, case, held) -> None:
    """The connection's ``reserve__upDown__connection__node (rs, up, link, elec)`` becomes ``reserve__upDown__storage (rs,
    up, bat)`` with its max_share, and the storage holds the 20 at elec as the connection did.  With the link inactive in
    the alternative the new link is inactive there too: neither model holds reserve (shortfall 20)."""
    link = (f"rs_{case}", "up", f"bat_{case}")
    assert {(cls, byname) for cls, byname in entities if cls.startswith("reserve__upDown__") and byname[0] == f"rs_{case}"} == {
        ("reserve__upDown__storage", link), ("reserve__upDown__group", (f"rs_{case}", "up", f"g_{case}"))}
    assert written[("reserve__upDown__storage", link)][("max_share", "cases")] == 1.0
    old, new = solved
    assert (_reserve(old, f"link_{case}"), _reserve(new, _process(case))) == pytest.approx((held, held), abs=1e-6)
    for step in solved:
        assert _shortfall(step, f"g_{case}") == pytest.approx(20.0 - held, abs=1e-6)


@pytest.mark.parametrize("case", ["flow_group", "units_flow_group"])
def test_the_flows_of_a_group_become_the_storage_member(solved, entities, case) -> None:
    """The connection at elec, or both units' flows at elec (the charging draw and the discharge), in fg (max_instant_flow
    9): the storage's net flow at elec is the member, its discharge capped at 9 as before."""
    assert {(cls, byname) for cls, byname in entities if byname[0] == f"fg_{case}" and cls != "flowGroup"} == {
        ("flowGroup__storage", (f"fg_{case}", f"bat_{case}"))}
    assert _discharge(_case_flows(solved[1], case), case)[1] == pytest.approx(9.0, abs=1e-6)


def test_one_discharging_unit_keeps_its_one_way_efficiency(solved) -> None:
    """The 100 MWh of the full bat give 90 at elec; peak gives the other 110."""
    flows = _case_flows(solved[1], "one_unit")
    assert _discharge(flows, "one_unit")[0] == pytest.approx(90.0, abs=1e-6)
    assert flows[("peak_one_unit", "peak_one_unit", "elec_one_unit")][0] == pytest.approx(110.0, abs=1e-6)


# ── --rename and the report ──────────────────────────────────────────────────────────────────────────────────────


def test_rename_gives_the_converted_storage_its_new_name(flat, written, entities) -> None:
    """The copy has storage bat_new on the node (no storage bat_renamed); the report's summary names the old node, the new
    storage and its node; the internal names follow the new name."""
    assert ("storage", ("bat_new",)) in entities and ("storage", ("bat_renamed",)) not in entities
    assert _in_database(flat.new, lambda db: [e["name"] for e in db.find_entities(entity_class_name="storage__node")
                                              if tuple(e["entity_byname"]) == ("bat_new", "elec_renamed")]
                        ) == ["bat_new__elec_renamed"]
    assert "bat_renamed -> storage bat_new (round_trip_simultaneous_allowed) on node elec_renamed" \
        in flat.result.report_text()
    assert flat.result.converted["bat_renamed"].renames == {"bat_renamed": "bat_new|state", "link_renamed": "bat_new|flow"}
    assert written[("storage", ("bat_new",))][("storage_method", "cases")] == "round_trip_simultaneous_allowed"


def test_a_rename_that_is_not_valid_is_an_error(flat, tmp_path) -> None:
    """A name with the separator, surrounding spaces or none at all, an unknown storage, a name another storage has, a
    storage that is not converted, a name whose internal names a node has: one ValueError names them all, and no copy."""
    from flextool.update_flextool.flatten_storages import flatten_database

    out = tmp_path / "out.sqlite"
    renames = {"bat_low": "B|x", "bat_away": " bat2", "bat_cancelled": "", "nope": "x", "bat_units": "B2_away",
               "B2_away": "es2", "bat_priced": "z"}
    with pytest.raises(ValueError, match="^--rename: ") as err:
        flatten_database(flat.old, out, storages=["bat_low", "bat_away", "bat_cancelled", "bat_units", "bat_priced"],
                         renames=renames)
    problems = str(err.value).removeprefix("--rename: ").split("; ")
    rule = "a storage name is not empty, has no surrounding spaces and no '|' (the separator of its internal names)"
    assert problems == [
        f"bat_low=B|x: {rule}", f"bat_away= bat2: {rule}", f"bat_cancelled=: {rule}", "nope: no storage of this name",
        "bat_units=B2_away: storage B2_away exists",
        "B2_away=es2: storage B2_away is not converted (see the report's reasons)",
        "bat_priced=z: the internal name z|state is taken by a node, unit or connection"]
    assert not out.exists()


# ── the storages that are left alone ─────────────────────────────────────────────────────────────────────────────


def _acting_limit(method: str, limit: str, value: float):
    """A limit on the connection's own flow capacity under a method that reads it: a built-in storage's flow capacity has
    no limits of its own."""
    invest = dict(invest_method=method, lifetime_technical=20.0)
    return R1, _connection_twin(**invest, invest_cost_energy=1.0, connection={limit: value, "invest_cost": 1.0, **invest})


_EMPTY_MAP = b64({"index_type": "str", "index_name": "period", "data": []}, "map")
_NOT_A_BALANCE_NODE = (R1[0], [v if v[:3] != ["node", "elec", "node_type"] else
                               ["node", "elec", "node_type", b64("balance_within_period", "str")] for v in R1[1]])
#: case -> (the system around elec, the old storage, what the reason says)
KEPT = {
    "second_connection": (R1, _with(_connection_twin(), [["connection", "link2", None],
                                                         ["connection__node__node", ["link2", "elec", "bat"], None]],
                                    [["connection", "link2", "existing", b64(10.0)]]), "connection link2_second_connection"),
    "min_load": (R1, _units(unit={"min_load": 0.2}, storage_state_start=0.0),
                 "unit chg_min_load has min_load (not carried by a built-in storage)"),
    "lifetime": (R1, _connection_twin(connection={"lifetime_technical": 30.0}), "lifetime_technical"),
    "part_limit": (R1, _connection_twin(connection={"invest_method": "invest_total", "invest_max_total": 10.0}),
                   "limits its flow capacity with invest_max_total"),
    "two_way_profile": (R1, _with(_connection_twin(), [["connection__profile", ["link", "wind_profile"], None]],
                                  [["connection__profile", ["link", "wind_profile"], "profile_method",
                                    b64("upper_limit", "str")]]),
                        "connection link_two_way_profile has profile wind_profile on both directions"),
    "non_sync_group": (R1, _with(_connection_twin(), [["group", "g_ns", None], ["group__node", ["g_ns", "bat"], None]],
                                 [["group", "g_ns", "has_non_synchronous", b64("yes", "str")]]), "has_non_synchronous"),
    "stochastic_node_only": (R1, _with(_connection_twin(), [["group", "g_st", None],
                                                            ["group__node", ["g_st", "elec"], None]],
                                       [["group", "g_st", "include_stochastics", b64("yes", "str")]]),
                             "g_st_stochastic_node_only"),
    "life_extension": (R1, _connection_twin(connection={"life_extension_years": 5.0}), "life_extension_years"),
    "existing_flow_without_energy": (R1, _drop(_connection_twin(connection={"existing": 2.0}), "storage", "bat",
                                               "number_of_existing_storages"),
                                     "it has existing capacity where the storage has no number_of_existing_storages"),
    # bat in kg: the units' efficiencies carry the unit conversion, which one efficiency cannot
    "kg_node": (R1, _units(node={"unit_of_measure": "kg"}, storage_state_start=0.0), "another unit"),
    "reserve_on_one_unit": (R1, _with(_units(storage_state_start=0.0),
                                      [["reserve__upDown__unit__node", ["primary", "up", "dis", "elec"], None]],
                                      [["reserve__upDown__unit__node", ["primary", "up", "dis", "elec"], "max_share",
                                        b64(0.5)]]), "reserve__upDown__unit__node primary__up__dis_reserve_on_one_unit__"
                            "elec_reserve_on_one_unit: unit dis_reserve_on_one_unit holds reserve of its own"),
    # an efficiency above 1 between two nodes in the same unit is a unit conversion: no storage efficiency
    "efficiency_above_one": (R1, _units(eta=1.2, storage_state_start=0.0), "outside (0, 1]"),
    "storage_life_extension": (R1, _connection_twin(life_extension_years=5.0), "life_extension_years"),
    # a reserve requirement on a group of bat's (the group's demand counts bat's inflow)
    "reserve_group": (R1, _with(_connection_twin(), [["group", "g_res", None], ["group__node", ["g_res", "bat"], None],
                                                     ["reserve__upDown__group", ["primary", "up", "g_res"], None]]),
                      "reserve__upDown__group"),
    # bat without slack and with an inflow: the built-in storage would get a spill
    "slack_added": (R1, _connection_twin(node={"inflow": _tmap([10.0, 10.0])}), "penalty_method off"),
    "node_not_balance": (_NOT_A_BALANCE_NODE, _connection_twin(), "not a balance node"),
    # units that are not one flow capacity: 0.8 and 0.75 have no square root of one round trip each way, 22.5 and 15 MW are
    # two sizes, two units each invested on its own are two capacities, and the storage has no availability like theirs
    "units_efficiencies": (R1, _units(eta=0.8, eta_d=0.75, storage_state_start=0.0), "different efficiencies"),
    "units_sizes": (R1, _units(size_d=15.0, storage_state_start=0.0), "one flow capacity for both"),
    "units_invested_apart": (R1, _units(count=None, invest_method="invest_no_limit", invest_cost_energy=1.0,
                                        lifetime_technical=20.0, storage_state_start=0.0,
                                        unit=dict(invest_cost=1.0, invest_method="invest_no_limit",
                                                  lifetime_technical=20.0)), "invested on their own"),
    "units_availability": (R1, _units(unit={"availability": 0.5}, storage_state_start=0.0),
                           "another availability than the storage"),
    # the connection's flow at bat (the storage side), and the draw of the charging unit alone, have no built-in counterpart
    "flow_at_the_storage": (R1, _with_flow_group(_connection_twin(), ("flowGroup__connection__node", "link", "bat")),
                            "flowGroup__connection__node fg_flow_at_the_storage__link_flow_at_the_storage__"
                            "bat_flow_at_the_storage"),
    "flow_of_one_unit": (R1, _with_flow_group(_units(storage_state_start=0.0), ("flowGroup__unit__node", "chg", "elec")),
                         "flowGroup fg_flow_of_one_unit has the flows at elec_flow_of_one_unit of chg_flow_of_one_unit but "
                         "not of dis_flow_of_one_unit"),
    # one existing unit: the connection's existing 100 MW per 100 MWh is the ratio 1, the constraint says 0.5
    "tie_existing_ratio": (R3, _rt_tied(count=1.0), "cannot match exactly"),
    # the old row ties only the investment; a tied built-in storage also retires together
    "tie_retire": (R3, _with_invest_method(_rt_tied(), "invest_retire_no_limit"), "allows retirement"),
    # no unit_size_energy to set the flow size from (a refusal, not a crash)
    "tie_no_energy_size": (R3, _drop(_rt_tied(), "storage", "bat", "unit_size_energy"), "no unit_size_energy above 0"),
    **{f"acts_{limit}": (*_acting_limit(method, limit, value),
                         f"connection link_acts_{limit} limits its flow capacity with {limit}")
       for method, limit, value in (("invest_period", "invest_max_period", 5.0), ("invest_period", "invest_min_period", 1.0),
                                    ("cumulative_limits", "cumulative_max_capacity", 50.0))},
    # invest_period on both and only the connection's invest_max_period: the storage's missing one (or an empty map, which
    # cancels a value) is an input error of the old model, which must not become a valid storage with the energy limit 30
    **{f"no_maximum_{what}": (R3, _tied_with_limits("invest_period", "invest_max_period", 15.0, own),
                              f"storage bat_no_maximum_{what} has invest_method invest_period but no invest_max_period (an "
                              "input error") for what, own in (("given", None), ("in_an_empty_map", _EMPTY_MAP))},
    # the next four fail in one of the alternatives :data:`_LATER_KEPT`, whose scenario the reason names
    "efficiency_ignored_below": (R1, _connection_twin(), "last_test"),
    "part_without_its_storage": (R1, _connection_twin(), "second_test"),
    "two_storages_on_the_node": (R1, _connection_twin(), "second_test"),
    "limits_in_two_alternatives": (R3, _tied_with_limits("invest_period", "invest_max_period", float("inf"), 20.0),
                                   "second_test"),
}
#: efficiency_ignored_below: no_losses_no_variable_cost in ``second`` ignores every efficiency below it, but ``last`` gives the
#: efficiency 0.8 above it: the old model has a round trip of 1 there (the method wins), the written alternatives 0.64.
#: part_without_its_storage: bat is off in ``second`` and link is not.  two_storages_on_the_node: B2 is on elec beside bat.
#: limits_in_two_alternatives: the storage's own invest_max_period 20 and the connection's inf below, the connection's 15 in
#: ``second``: the old model limits the energy to min(20, 30) = 20 there, but the written 30 would win over the 20 below.
_LATER_KEPT = {
    "second": ([["storage", "B2", None], ["storage__node", ["B2", "elec_two_storages_on_the_node"], None]],
               [["connection", "link_efficiency_ignored_below", "transfer_method", b64("no_losses_no_variable_cost", "str")],
                inactive("storage", "bat_part_without_its_storage"), inactive("node", "bat_part_without_its_storage"),
                *(["storage", "B2", name, b64(value)] for name, value in (
                    ("storage_method", "round_trip_combined_limit"), ("unit_size_energy", 10.0), ("unit_size_flow", 1.0))),
                ["connection", "link_limits_in_two_alternatives", "invest_max_period", b64(15.0)]]),
    "last": ([], [["connection", "link_efficiency_ignored_below", "efficiency", b64(0.8)]]),
}


@pytest.fixture(scope="module")
def kept(tmp_path_factory) -> dict[str, str]:
    """The tool on :data:`KEPT`: case -> its reasons, which the report has under the name of the storage.  With nothing
    converted there is no copy, and the database is left as it was."""
    path = _database(tmp_path_factory, {"cases": _side_by_side(KEPT), **_LATER_KEPT})
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    out, result = _flatten(path, KEPT)
    assert not result.converted, list(result.converted)
    assert not out.exists()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    lines = result.report_text().splitlines()
    for case in KEPT:
        reasons = result.refused[f"bat_{case}"]
        first = lines.index(f"not converted: storage bat_{case}") + 1
        assert reasons and lines[first:first + len(reasons)] == [f"  {reason}" for reason in reasons]
    return {case: " ".join(result.refused[f"bat_{case}"]) for case in KEPT}


@pytest.mark.parametrize("case", list(KEPT))
def test_a_storage_that_cannot_be_carried_exactly_is_left_alone(kept, case) -> None:
    reason = KEPT[case][2]
    assert reason not in f"bat_{case}", "every reason names the storage: a part of its name would tell nothing"
    assert reason in kept[case]


def test_the_reasons_in_words(kept) -> None:
    assert "energy" in kept["acts_invest_max_period"]
    assert "link_part_without_its_storage" in kept["part_without_its_storage"]
    assert "B2" in kept["two_storages_on_the_node"]
    assert "invest_max_period would be 30 where the old model limits the energy to 20" in kept["limits_in_two_alternatives"]


def test_command_line_writes_the_report_and_never_overwrites(tmp_path_factory) -> None:
    from flextool.cli.cmd_flatten_storages import main

    path = _database(tmp_path_factory, {"cases": _side_by_side({"cli": (R1, _connection_twin())})})
    out = path.with_name(path.stem + "_flattened.sqlite")
    assert main([str(path), "--storages", "bat_cli", "--dry-run"]) == 0
    assert not out.exists()
    report = path.with_name(path.stem + "_flattened.flatten_storages.txt").read_text(encoding="utf-8")
    assert ("converted: storage bat_cli: round_trip_simultaneous_allowed on node elec_cli (from node bat_cli and "
            "connection link_cli)" in report)
    out.write_bytes(b"")
    assert main([str(path), "--storages", "bat_cli"]) == 1
    assert out.read_bytes() == b""
