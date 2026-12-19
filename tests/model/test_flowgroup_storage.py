"""A built-in storage in a flow group (``flowGroup__storage``): its net flow at its node is a member as a connection's
is (discharge into the node positive, the charging draw from it negative), with the group's limits.

The base is ST-3a's (``tests/model/test_round_trip_storage.py``): balance node ``elec``, unit ``cheap`` (10 CUR/MWh,
1000 MW), unit ``peak`` (100 CUR/MWh), 1-h steps; storage ``S`` on ``elec``, E 100 MWh, F 22.5 MW.

F1, a binding ``max_instant_flow`` (R1: two steps, elec [0, -80], cheap in t1 only; 0.9 each way, empty at the
start).  Without the group: t1 charge 22.5, t2 discharge 20.25.  With fg {S} and ``max_instant_flow`` 9: the net flow
of S into elec is at most 9, so t2 discharges 9 at elec (10 from the state) and t1 charges 10 into S, drawing
10 / 0.9 = 11.111 from elec.  peak 80 - 9 = 71.  Cost 11.111 * 10 + 71 * 100 = 7211.11.  The twin (a
``node_is_the_storage`` storage and a connection, the connection in the group at elec) has the same cost.

F2, a mixed group and the sign convention (one step; elec -50; node far -30, fed only by connection ``line``
elec -> far, 100 MW, no losses; S efficiency 1, 50 MWh in it): fg {cheap at elec, line at elec, S},
``max_instant_flow`` 15.  net = cheap + S_net - line = (80 - peak - S_net) + S_net - 30 = 50 - peak <= 15: peak 35.
S discharges its 22.5 (free; it saves cheap's 10), cheap 80 - 35 - 22.5 = 22.5.  Cost 22.5 * 10 + 35 * 100 = 3725.
With S counted with the wrong sign the limit would not bind (peak 0), with the line's wrong sign peak would be 95, and
with S left out 12.5.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache, b64
from tests.model.test_round_trip_storage import R1_BASE, R1_SIZES, _base, _flows, _obj, _round_trip, _tmap

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _run(tmp_path_factory, name: str, *parts: tuple[list, list]):
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=[v for p in parts for v in p[1]],
                                  base_chain=["init"], entities=[e for p in parts for e in p[0]])
    return list(steps.values())[-1]


def _flow_group(*members: tuple[str, list[str]], **params: float) -> tuple[list, list]:
    """``(entities, values)`` of flow group ``fg`` with *members* ``(class, its elements after fg)`` and *params*."""
    entities = [["flowGroup", "fg", None], *([cls, ["fg", *elements], None] for cls, elements in members)]
    return entities, [["flowGroup", "fg", k, b64(float(v), "float")] for k, v in params.items()]


STORAGE_MEMBER = ("flowGroup__storage", ["S"])


# ── F1: a binding max_instant_flow on a storage member ─────────────────────────────────────────────────────────────


def _f1(tmp_path_factory):
    return _run(tmp_path_factory, "fgs_f1", _base(**R1_BASE),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES),
                _flow_group(STORAGE_MEMBER, max_instant_flow=9.0))


@pytest.mark.solver
def test_f1_max_instant_flow_binds_the_storage(tmp_path_factory) -> None:
    step = _f1(tmp_path_factory)
    flows = _flows(step)
    assert flows[("S|flow", "S|state", "elec")][:2] == pytest.approx([0.0, 9.0], abs=1e-6)
    assert flows[("S|flow", "elec", "S|state")][:2] == pytest.approx([10.0, 0.0], abs=1e-6)
    assert flows[("cheap", "cheap", "elec")][:2] == pytest.approx([10.0 / 0.9, 0.0], abs=1e-6)
    assert flows[("peak", "peak", "elec")][:2] == pytest.approx([0.0, 71.0], abs=1e-6)
    # The objective is in scaled units: compare with R1 without the group (6225, test_round_trip_storage).
    free = _run(tmp_path_factory, "fgs_r1", _base(**R1_BASE), _round_trip(number_of_existing_storages=1.0, **R1_SIZES))
    assert _obj(step) / _obj(free) == pytest.approx((10.0 / 0.9 * 10.0 + 71.0 * 100.0) / 6225.0, rel=1e-9)


@pytest.mark.solver
def test_f1_twin_connection_member(tmp_path_factory) -> None:
    from tests.model.test_round_trip_storage import _twin

    twin = _run(tmp_path_factory, "fgs_f1_twin", _base(**R1_BASE), _twin(energy=100.0, flow=22.5, storage_state_start=0.0),
                _flow_group(("flowGroup__connection__node", ["link", "elec"]), max_instant_flow=9.0))
    assert _obj(twin) == pytest.approx(_obj(_f1(tmp_path_factory)), rel=1e-9)


# ── F2: a mixed group (unit + connection + storage) and the sign convention ───────────────────────────────────────


def _far() -> tuple[list, list]:
    entities = [["node", "far", None], ["connection", "line", None],
                ["connection__node__node", ["line", "elec", "far"], None]]
    values = [["node", "far", "node_type", b64("balance", "str")], ["node", "far", "inflow", _tmap([-30.0])],
              ["connection", "line", "virtual_unitsize", b64(100.0, "float")],
              ["connection", "line", "existing", b64(1.0, "float")],
              ["connection", "line", "efficiency", b64(1.0, "float")]]
    return entities, values


def _f2(tmp_path_factory, *members: tuple[str, list[str]], name: str):
    group = _flow_group(*members, max_instant_flow=15.0) if members else ([], [])
    return _run(tmp_path_factory, name, _base(steps=1, inflow=[-50.0], cheap_avail=[1.0]), _far(),
                _round_trip(number_of_existing_storages=1.0, **R1_SIZES, efficiency=1.0, storage_state_start=0.5),
                group)


@pytest.mark.solver
def test_f2_mixed_group_sign_convention(tmp_path_factory) -> None:
    step = _f2(tmp_path_factory, ("flowGroup__unit__node", ["cheap", "elec"]),
               ("flowGroup__connection__node", ["line", "elec"]), STORAGE_MEMBER, name="fgs_f2")
    flows = _flows(step)
    assert flows[("peak", "peak", "elec")][0] == pytest.approx(35.0, abs=1e-6)
    assert flows[("cheap", "cheap", "elec")][0] == pytest.approx(22.5, abs=1e-6)
    assert flows[("line", "elec", "far")][0] == pytest.approx(30.0, abs=1e-6)
    # Without the limit: S 22.5, cheap 57.5, no peak: 575 (the objective is in scaled units).
    free = _f2(tmp_path_factory, name="fgs_f2_free")
    assert _obj(step) / _obj(free) == pytest.approx((22.5 * 10.0 + 35.0 * 100.0) / 575.0, rel=1e-9)


# ── F3: a node_is_the_storage storage has no flows of its own ─────────────────────────────────────────────────────


def test_f3_node_is_the_storage_member_is_an_error() -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.engine.input._storage_view import build_storage_view

    with pytest.raises(FlexToolConfigError, match=r"flowGroup__storage \(fg, S\).*node_is_the_storage.*"
                                                  r"flowGroup__unit__node, flowGroup__connection__node"):
        build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": "node_is_the_storage"},
                           node_types={"elec": "balance"}, unit_sizes={"S": 100.0}, values={}, defaults={},
                           entity_names=set(), flow_group_links=[("fg", "S")], warn=False)


def test_f3_built_in_member_is_its_connection_at_its_node() -> None:
    from flextool.engine.input._storage_view import build_storage_view

    view = build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": "round_trip_combined_limit"},
                              node_types={"elec": "balance"}, unit_sizes={"S": 100.0},
                              values={"unit_size_flow": {"S": 22.5}}, defaults={}, entity_names=set(),
                              flow_group_links=[("fg", "S")], warn=False)
    assert view.flow_group_links == {("fg", "S"): ("fg", "S|flow", "elec")}


def test_f3_the_input_derivation_route_sees_the_member(tmp_path_factory) -> None:
    """``StorageViewMapping`` (validators and the input CSVs) lists the storage's connection as the member."""
    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping
    from flextool.update_flextool.db_handle import open_database_mapping
    from tests.engine._unit_db import make_db

    parts = (_base(**R1_BASE), _round_trip(number_of_existing_storages=1.0, **R1_SIZES),
             _flow_group(STORAGE_MEMBER, max_instant_flow=9.0))
    url, _scen = make_db(tmp_path_factory, alt="fgs_f3", values=[v for p in parts for v in p[1]],
                         base_chain=["init"], entities=[e for p in parts for e in p[0]])
    with open_database_mapping(url) as db:
        members = {tuple(e["entity_byname"]) for e in StorageViewMapping(db).find_entities(
            entity_class_name="flowGroup__connection__node")}
    assert ("fg", "S|flow", "elec") in members
