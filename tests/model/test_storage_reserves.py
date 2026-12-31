"""Reserves from a built-in storage (``reserve__upDown__storage``, data version 85, ST-5b): the hand-derived
cases of ``specs/release_4.8.0/st5/spec.md`` and their twins.

The base is ST-3a's (``tests/model/test_round_trip_storage.py``): balance node ``elec``, unit ``cheap`` (10 CUR/MWh,
1000 MW), 1-h steps.  The storage: E 100, F 22.5, efficiency 0.81 (0.9 each way; a one-way storage here takes 0.9 on
its one way).  A reserve ``rs`` of group ``g`` {elec} with penalty 5000 CUR/MW; only the storage provides it unless a
case says otherwise.

A built-in storage provides through its connection (``reserve__upDown__connection__node``: the net position, so its
upward reserve is the free capacity into elec plus the draw it can stop), up to ``max_share`` of its capacity at elec.
The storage's link names no node: the reserve is at the storage's ``storage__node`` node.

The cases stand side by side in one model of one step, each a system of its own (:data:`CASES`): every name of case ``c``
ends with ``_c``.  The two integer cases (:data:`EXCLUSIVE`) are a model of their own, since a mixed-integer solve may stop
within its gap, which grows with the costs of the other cases.  A twin is the same case with a ``node_is_the_storage``
storage on node ``bat`` and the connection ``link``.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.db_utils import named_apart
from tests.engine._unit_db import RunCache, b64, inactive, utf8
from tests.model import test_round_trip_storage as rt
from tests.model.test_round_trip_storage import ETA, R1_SIZES, _base, _flows, _round_trip
from tests.model.test_storage_flow_links import _profile

_RUNS = RunCache()
STORAGE = "reserve__upDown__storage"
LINK = "reserve__upDown__connection__node"
UNIT = "reserve__upDown__unit__node"


def _group(method: str = "timeseries_only", reservation: float | None = None, duration: float | None = None,
           ud: str = "up") -> tuple[list, list]:
    entities = [["reserve", "rs", None], ["group", "g", None], ["group__node", ["g", "elec"], None],
                ["reserve__upDown__group", ["rs", ud, "g"], None]]
    values = [["reserve__upDown__group", ["rs", ud, "g"], "reserve_method", b64(method, "str")],
              ["reserve__upDown__group", ["rs", ud, "g"], "penalty_reserve", b64(5000.0, "float")]]
    if reservation is not None:
        values.append(["reserve__upDown__group", ["rs", ud, "g"], "reservation", b64(reservation, "float")])
    if duration is not None:
        values.append(["reserve__upDown__group", ["rs", ud, "g"], "reserve_duration", b64(duration, "float")])
    return entities, values


def _provider(cls: str, element: str, ud: str = "up", **params) -> tuple[list, list]:
    byname = _byname(cls, element, ud)
    return ([[cls, byname, None]], [[cls, byname, k, b64(float(v), "float")] for k, v in params.items()])


def _byname(cls: str, element: str, ud: str) -> list[str]:
    """A storage's link names no node (its node is the storage's); a unit's or connection's link names node elec."""
    return ["rs", ud, element] if cls == STORAGE else ["rs", ud, element, "elec"]


def _join(*parts: tuple[list, list]) -> tuple[list, list]:
    return [e for p in parts for e in p[0]], [v for p in parts for v in p[1]]


def _reserve(step, process: str) -> float:
    """The reserve process *process* holds in the first step, MW."""
    sizes = {str(p): float(v) for p, v in utf8(step.flex_data.p_unitsize.frame).select("p", "value").iter_rows()}
    frame = utf8(step.solution.value("v_reserve")).filter(pl.col("p") == process).sort("d", "t")
    return float(frame["value"][0]) * sizes[process] if frame.height else 0.0


def _shortfall(step, group: str = "g") -> float:
    """The reserve shortfall of *group* in the first step, MW (vq_reserve times its scale)."""
    from flextool.engine.model._reserve import reserve_shortfall_scale

    def first(frame: pl.DataFrame) -> float:
        frame = utf8(frame).filter(pl.col("g") == group)
        axes = [c for c in ("d", "t") if c in frame.columns]
        return float((frame.sort(axes) if axes else frame)["value"][0])

    scale = reserve_shortfall_scale(step.flex_data)
    return first(step.solution.value("vq_reserve")) * (1.0 if scale is None else first(scale.frame))


def _inactive_provider(cls: str, element: str, **params) -> tuple[list, list]:
    entities, values = _provider(cls, element, **params)
    return entities, values + [inactive(cls, _byname(cls, element, "up"))]


# ── the cases ───────────────────────────────────────────────────────────────────────────────────────────────────
#
# One step; elec -50 met by cheap, but for R2.
#
# R1: upward reserve from free discharge capacity plus the charging it can stop.  S half full (50 MWh); the discharge
# costs 1 CUR/MWh (so it is not used for nothing); max_share 1.  max_share caps the connection at F = 22.5, so the
# reservation is 20 here: 22.5 - d >= 20, d 2.5 (saves 9 per MWh), no charge.  The same under combined_limit.
#
# R1 with its one provider's link inactive in the run's alternative (the classes are active by default): the link is not
# in the model, so the provider holds no reserve and the whole reservation of 20 is short; the discharge is free to go to
# its 22.5.  The storage link also drops the connection link the storage view projects from it.  Same for a unit link
# (cheap, max_share 1: it would hold the 20 if active) and for the twin's connection link.
#
# R2: exclusive_mip counts only the direction the storage is set to.  elec +16 with no other outlet (spill 10 000), S
# empty: the storage must charge, drawing 16 (14.4 into the storage).  Reservation 30.  While charging, the upward
# reserve is the charging it can stop: 16, shortfall 14 (the connection's exact rule).
#
# R4: reserve_duration through the internal state node.  discharge_only, efficiency 0.9 (one way), 6 MWh stored,
# reservation 15 for 2 h: the storage holds r with 6 >= r * 2 / 0.9 (the energy it would take): r 2.7.  Discharging
# would cost 2500 per MW of lost reserve and save 10, so d 0.
#
# R5: large_failure: the storage's discharge is the failure.  S full, discharging is free; large_failure_only with the
# storage's large_failure_ratio 1 (no max_share: it offers no reserve); cheap holds at most 0.01 * 1000 = 10 MW.
# Discharging d needs d of reserve, so the storage discharges 10 (not 15 or 22.5): a shortfall would cost 5000 per MW,
# the energy saves only 10.  Two such storages in one entity (r5_two, 45 MW together) with *equal_subunit_share*: one of them fails, with half of the discharge d
# and half of the reserve o <= 45 - d that the two hold: (d + o) / 2 <= o + 10, so d <= o + 20: d 32.5, o 12.5.
#
# R6: increase_reserve_ratio of a storage counts its discharge and its charging draw.  dynamic_only reserve; S
# (max_share 0: it offers no reserve) with increase_reserve_ratio 0.1 and its charge fixed by a profile at 0.5 (11.25 into
# the storage, drawing 12.5); the discharge costs 20 (more than cheap), so d = 0.  Nobody provides: the shortfall is the
# requirement 0.1 * (0 + 12.5) = 1.25.
#
# R7: a round_trip storage's charge or discharge profile and its net reserve (the reserves page).  S (simultaneous_allowed)
# half full; max_share 1; reservation 20.  The upward reserve is the free discharge capacity plus the charging it can stop,
# the downward reserve the discharge it can stop plus the free charging capacity, each within the profile.
#   up:   discharge upper_limit 0: only stopping a charge counts, so S charges with a draw of 20 (18 into the storage):
#         reserve 20, no shortfall (cost 700).
#   down: charge upper_limit 0, the discharge costs 50: only stopping a discharge counts, so S discharges 20: reserve 20,
#         no shortfall.
#   down, discharge lower_limit 0.4 (d >= 9), the discharge costs 50: d = 9 and the reserve 20 comes from the free
#         charging capacity (25 of draw), no shortfall.
#   up, charge lower_limit 0.4 (c >= 9 into the storage), the discharge costs 50: c = 9, d = 0 and the reserve 20
#         comes from the free discharge capacity (22.5), no shortfall.
# The lower_limit on a storage with one direction only: no other flow takes the reserve over.  It runs at its flow size and
# can stop all but the 9: charging (22.5 - 9) / 0.9 = 15 MW at elec, discharging 13.5.  Before, the row counted a flow that
# the storage does not have, so it held 20.

R1_BASE = _base(steps=1, inflow=[-50.0], cheap_avail=[1.0], peak=False)
_SIZES = dict(number_of_existing_storages=1.0, **R1_SIZES)


def _r1(method: str = "round_trip_simultaneous_allowed", *, start: float = 0.5, cost: float = 1.0):
    return _round_trip(**_SIZES, storage_state_start=start, other_operational_cost=cost, storage_method=method)


def _twin(**kwargs):
    return rt._twin(energy=100.0, flow=22.5, **kwargs)


#: The built-in connection pays the cost on the discharge only; the twin's on both arcs (no charge here).
_R1_TWIN = _twin(storage_state_start=0.5, connection=dict(other_operational_cost=1.0))
_20 = _group(reservation=20.0)


def _r7(ud: str, target: str, method: str, value: float, storage):
    return _join(storage, _group(reservation=20.0, ud=ud), _provider(STORAGE, "S", ud=ud, max_share=1.0),
                 _profile("storage__profile", ["S", "f"], [value], method, target))


#: case -> (the storage, its reserve and provider, MW of charge into the storage, of discharge at elec, of reserve held (None:
#: it may hold more than it needs, at no cost), of shortfall).
CASES = {
    "r1": (_join(_r1(), _20, _provider(STORAGE, "S", max_share=1.0)), 0.0, 2.5, 20.0, 0.0),
    "r1_combined": (_join(_r1("round_trip_combined_limit"), _20, _provider(STORAGE, "S", max_share=1.0)), 0.0, 2.5, 20.0, 0.0),
    "r1_twin": (_join(_R1_TWIN, _20, _provider(LINK, "link", max_share=1.0)), 0.0, 2.5, 20.0, 0.0),
    "off_storage": (_join(_r1(), _20, _inactive_provider(STORAGE, "S", max_share=1.0)), 0.0, 22.5, 0.0, 20.0),
    "off_unit": (_join(_r1(), _20, _inactive_provider(UNIT, "cheap", max_share=1.0)), 0.0, 22.5, 0.0, 20.0),
    "off_twin": (_join(_R1_TWIN, _20, _inactive_provider(LINK, "link", max_share=1.0)), 0.0, 22.5, 0.0, 20.0),
    "r4": (_join(_round_trip(**_SIZES, storage_state_start=0.06, storage_method="discharge_only", efficiency=ETA),
                 _group(reservation=15.0, duration=2.0), _provider(STORAGE, "S", max_share=1.0)), 0.0, 0.0, 2.7, 12.3),
    "r4_twin": (_join(_twin(transfer="unidirectional", swap=True, storage_state_start=0.06),
                      _group(reservation=15.0, duration=2.0), _provider(LINK, "link", max_share=1.0)), 0.0, 0.0, 2.7, 12.3),
    "r5": (_join(_round_trip(**_SIZES, storage_state_start=1.0), _group(method="large_failure_only"),
                 _provider(STORAGE, "S", large_failure_ratio=1.0), _provider(UNIT, "cheap", max_share=0.01)),
           0.0, 10.0, 0.0, 0.0),
    "r5_two": (_join(_round_trip(**{**_SIZES, "number_of_existing_storages": 2.0}, storage_state_start=1.0, large_failure_method="equal_subunit_share"),
                     _group(method="large_failure_only"), _provider(STORAGE, "S", large_failure_ratio=1.0),
                     _provider(UNIT, "cheap", max_share=0.01)), 0.0, 32.5, 12.5, 0.0),
    "r5_twin": (_join(_twin(storage_state_start=1.0), _group(method="large_failure_only"),
                      _provider(LINK, "link", large_failure_ratio=1.0), _provider(UNIT, "cheap", max_share=0.01)),
                0.0, 10.0, 0.0, 0.0),
    "r6": (_join(_r1(cost=20.0), _group(method="dynamic_only"),
                 _provider(STORAGE, "S", max_share=0.0, increase_reserve_ratio=0.1),
                 _profile("storage__profile", ["S", "f"], [0.5], "fixed", "charge")), 11.25, 0.0, 0.0, 1.25),
    "r7_up_discharge_upper": (_r7("up", "discharge", "upper_limit", 0.0, _r1()), 18.0, 0.0, None, 0.0),
    "r7_down_charge_upper": (_r7("down", "charge", "upper_limit", 0.0, _r1(cost=50.0)), 0.0, 20.0, None, 0.0),
    "r7_down_discharge_lower": (_r7("down", "discharge", "lower_limit", 0.4, _r1(cost=50.0)), 0.0, 9.0, None, 0.0),
    "r7_up_charge_lower": (_r7("up", "charge", "lower_limit", 0.4, _r1(cost=50.0)), 9.0, 0.0, None, 0.0),
    "charge_only": (_r7("up", "charge", "lower_limit", 0.4, _round_trip(**_SIZES, storage_state_start=0.5,
                                                                        storage_method="charge_only")), 22.5, 0.0, 15.0, 5.0),
    "discharge_only": (_r7("down", "discharge", "lower_limit", 0.4, _round_trip(
        **_SIZES, storage_state_start=0.5, storage_method="discharge_only")), 0.0, 22.5, 13.5, 6.5),
}
_30 = _group(reservation=30.0)
EXCLUSIVE = {
    "r2": (_join(_round_trip(**_SIZES, storage_method="round_trip_exclusive_mip"), _30, _provider(STORAGE, "S", max_share=1.0)),
           14.4, 0.0, 16.0, 14.0),
    "r2_twin": (_join(_twin(transfer="exclusive_mip", storage_state_start=0.0), _30, _provider(LINK, "link", max_share=1.0)),
                14.4, 0.0, 16.0, 14.0),
}


def _solved(tmp_path_factory, cases: dict, base):
    entities, values = [], [row for row in base[1] if row[0] == "timeset"]
    for case, (part, *_expected) in cases.items():
        rows = named_apart(f"_{case}", base[0] + part[0], [row for row in base[1] if row[0] != "timeset"] + part[1])
        entities += rows[0]
        values += rows[1]
    steps, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"reserves_{len(cases)}", values=values, base_chain=["init"],
                                          entities=entities)
    (step,) = steps.values()
    return step


@pytest.mark.solver
@pytest.mark.parametrize("case", [*CASES, *EXCLUSIVE])
def test_a_storage_holds_reserve_by_its_net_position(tmp_path_factory, case) -> None:
    if case in CASES:
        step = _solved(tmp_path_factory, CASES, R1_BASE)
    else:
        step = _solved(tmp_path_factory, EXCLUSIVE, _base(1, [16.0], peak=False))
    _part, charge, discharge, held, short = {**CASES, **EXCLUSIVE}[case]
    process, state = (f"link_{case}", f"bat_{case}") if "twin" in case else (f"S_{case}|flow", f"S_{case}|state")
    flows = _flows(step)
    assert flows.get((process, f"elec_{case}", state), [0.0]) == pytest.approx([charge], abs=1e-6)
    assert flows.get((process, state, f"elec_{case}"), [0.0]) == pytest.approx([discharge], abs=1e-6)
    found = _reserve(step, process)
    assert found >= 20.0 - 1e-6 if held is None else found == pytest.approx(held, abs=1e-6)
    assert _shortfall(step, f"g_{case}") == pytest.approx(short, abs=1e-6)


@pytest.mark.solver
def test_the_reserve_is_at_the_storages_node(tmp_path_factory) -> None:
    """The link (rs, up, S) names no node: the reserve is held at S's storage__node node, elec.  An inactive unit link gives
    the unit no reserve."""
    held = utf8(_solved(tmp_path_factory, CASES, R1_BASE).solution.value("v_reserve"))
    assert set(held.filter(pl.col("p") == "S_r1|flow")["n"]) == {"elec_r1"}
    assert held.filter(pl.col("p") == "cheap_off_unit").height == 0


# ── the view: where the links go, and the guards ───────────────────────────────────────────────────────────────


def _view(method: str = "round_trip_combined_limit", links=(), **params):
    from flextool.engine.input._storage_view import build_storage_view

    sizes = dict(unit_size_flow=22.5) if method != "node_is_the_storage" else {}
    params = {"unit_size_energy": 100.0, **sizes, **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": method},
                              node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                              values=values, defaults={}, reserve_links=list(links), warn=False)


def test_the_reserve_links() -> None:
    """A built-in storage's link is its connection's at its node, with every parameter (of each method)."""
    for method in ("round_trip_combined_limit", "discharge_only"):
        view = _view(method, links=[("rs", "up", "S"), ("rs", "down", "S")])
        assert view.reserve_links == {("rs", "up", "S"): ("rs", "up", "S|flow", "elec"),
                                      ("rs", "down", "S"): ("rs", "down", "S|flow", "elec")}


def test_reserve_guard_node_is_the_storage() -> None:
    """A node_is_the_storage storage has no flows of its own: its units and connections provide its reserves."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=r"reserve__upDown__storage \(rs, up, S\).*node_is_the_storage"):
        _view("node_is_the_storage", links=[("rs", "up", "S")])
