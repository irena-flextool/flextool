"""Built-in storage ``storage_method = round_trip`` (data version 85): the hand-derived cases of
``specs/release_4.8.0/st3/spec.md`` and the twins against ``node_is_the_storage`` + a connection.

Every model is ``tests/fixtures/tests.json`` alternative ``init`` (one period p2020, solve
``y2020_2day_dispatch``) plus an override alternative, built from JSON in the pytest tmp dir and migrated.  The
timeset ``2day`` is cut to the first ``steps`` 1-h steps.  Node ``elec`` is a balance node (penalties 10 000
CUR/MWh); unit ``cheap`` (10 CUR/MWh) and unit ``peak`` (100 CUR/MWh) have no input.  The storage ``S`` sits on
``elec`` with ``round_trip_efficiency`` 0.81, so the efficiency each way is eta = 0.9.  Its state starts fixed
(``fix_start``).

Sizes (D46): ``unit_size_energy`` E and ``unit_size_flow`` F; F is measured at the output of each direction: the
charge into the storage and the discharge into ``elec``.  The storage gives d / eta to discharge d at the node, and
the node gives c / eta to charge c into the storage.

The objective counts each operating cost times one factor k: the share of the year the solve stands for and the
discounting.  The tests read k from a case's known cost, ``objective / cost``, and check the other cases relative
to it.
"""
from __future__ import annotations

import math

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, b64_auto, time_map, utf8

STEPS = [f"t{i:04d}" for i in range(1, 73)]
_RUNS = RunCache()
ETA = 0.9


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


# ── model builders ───────────────────────────────────────────────────────────────────────────────────────────────


def _tmap(values: list[float]) -> list:
    """A time map over the first ``len(values)`` steps (0 after them)."""
    return time_map({STEPS[i]: v for i, v in enumerate(values)}, 0.0)


def _short_map(values: list[float]) -> list:
    """A time map over exactly the first ``len(values)`` steps."""
    return b64({"index_type": "str", "index_name": "time", "data": [[STEPS[i], v] for i, v in enumerate(values)]},
               "map")


def _base(steps: int, inflow: list[float], *, cheap_avail: list[float] | None = None, peak: bool = True,
          invest: bool = False):
    entities = [["node", "elec", None]]
    values = [["timeset", "2day", "timeset_duration",
               b64({"index_type": "str", "data": [["t0001", float(steps)]]}, "map")],
              ["node", "elec", "node_type", b64("balance", "str")],
              ["node", "elec", "inflow", _tmap(inflow)]]
    if cheap_avail is not None:
        entities += [["unit", "cheap", None], ["unit__outputNode", ["cheap", "elec"], None]]
        values += [["unit", "cheap", "existing", b64(1000.0, "float")],
                   ["unit", "cheap", "availability", _tmap(cheap_avail)],
                   ["unit__outputNode", ["cheap", "elec"], "other_operational_cost", b64(10.0, "float")]]
    if peak:
        entities += [["unit", "peak", None], ["unit__outputNode", ["peak", "elec"], None]]
        values += [["unit", "peak", "existing", b64(200.0, "float")],
                   ["unit__outputNode", ["peak", "elec"], "other_operational_cost", b64(100.0, "float")]]
    if invest:
        values.append(["solve", "y2020_2day_dispatch", "invest_periods",
                       b64({"value_type": "str", "data": ["p2020"]}, "array")])
    return entities, values


def _round_trip(**parameters):
    """``(entities, values)`` of the built-in storage ``S`` on ``elec``."""
    entities = [["storage", "S", None], ["storage__node", ["S", "elec"], None]]
    raw = {"storage_method": "round_trip", "round_trip_efficiency": ETA * ETA, "storage_start_end_method": "fix_start",
           "storage_state_start": 0.0, **parameters}
    values = [["storage", "S", k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items() if v is not None]
    return entities, values


def _twin(*, energy: float, flow: float, transfer: str = "regular", count: float = 1.0, swap: bool = False,
          connection: dict | None = None, **storage):
    """``(entities, values)`` of the twin: a ``node_is_the_storage`` storage on node ``bat`` and a connection
    ``link`` elec -> bat (bat -> elec when *swap*) with efficiency eta, ``virtual_unitsize`` *flow*."""
    from tests.db_utils import storage_rows

    ents, vals = storage_rows("bat", unit_size_energy=energy, number_of_existing_storages=count, pack=b64_auto,
                              described=True, storage_start_end_method="fix_start", **storage)
    ends = ["bat", "elec"] if swap else ["elec", "bat"]
    entities = [["node", "bat", None], *ents, ["connection", "link", None],
                ["connection__node__node", ["link", *ends], None]]
    raw = {"efficiency": ETA, "virtual_unitsize": flow, "existing": count, "transfer_method": transfer,
           **(connection or {})}
    # The battery node has no inflow, so no slack (as the built-in storage's state node): penalty_method off.
    values = [["node", "bat", "node_type", b64("balance", "str")], ["node", "bat", "penalty_method", b64("off", "str")],
              *vals,
              *(["connection", "link", k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items())]
    return entities, values


def _run(tmp_path_factory, base, part, name: str):
    entities = base[0] + part[0]
    values = base[1] + part[1]
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=values, base_chain=["init"],
                                  entities=entities)
    return list(steps.values())[-1]


def _flows(step) -> dict[tuple[str, str, str], list[float]]:
    """``{(process, source, sink): MW per step}`` (v_flow and v_flow_back × unit size)."""
    sizes = {str(p): float(v) for p, v in utf8(step.flex_data.p_unitsize.frame).select("p", "value").iter_rows()}
    out: dict[tuple[str, str, str], list[float]] = {}
    for var, back in (("v_flow", False), ("v_flow_back", True)):
        try:
            frame = step.solution.value(var)
        except (KeyError, ValueError):
            continue
        if frame is None:
            continue
        for (p, s, k), grp in utf8(frame).sort("d", "t").group_by(["p", "source", "sink"], maintain_order=True):
            key = (p, k, s) if back else (p, s, k)
            out[key] = [v * sizes[p] for v in grp["value"].to_list()]
    return out


def _value(step, var: str, **keys) -> list[float]:
    frame = utf8(step.solution.value(var))
    for col, val in keys.items():
        frame = frame.filter(pl.col(col) == val)
    return frame.sort(*[c for c in ("d", "t") if c in frame.columns])["value"].to_list()


def _obj(step) -> float:
    return float(step.solution.objective_in_user_units)


# ── R1: arbitrage and the three ways to give the sizes ───────────────────────────────────────────────────────────
#
# Two steps; elec inflow [0, -80]; cheap available only in t1.  S: E 100 MWh, F 22.5 MW.  t1: charge 22.5 into the storage (draws 25 from elec: cheap 25).  t2: the
# storage holds 22.5 MWh and gives 22.5 * 0.9 = 20.25 at elec (F 22.5 is not binding); peak 80 - 20.25 = 59.75.
# Cost 25 * 10 + 59.75 * 100 = 6225.

R1_BASE = dict(steps=2, inflow=[0.0, -80.0], cheap_avail=[1.0, 0.0])
R1_SIZES = dict(unit_size_energy=100.0, unit_size_flow=22.5)
METHODS = ("combined_limit", "simultaneous_allowed", "exclusive_mip")


def _r1(tmp_path_factory, name: str, **storage):
    return _run(tmp_path_factory, _base(**R1_BASE), _round_trip(number_of_existing_storages=1.0, **R1_SIZES, **storage),
                name)


@pytest.mark.solver
@pytest.mark.parametrize("method", METHODS)
def test_r1_arbitrage(tmp_path_factory, method) -> None:
    step = _r1(tmp_path_factory, f"r1_{method}", charge_discharge_method=method)
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")][:2] == pytest.approx([22.5, 0.0], abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")][:2] == pytest.approx([0.0, 20.25], abs=1e-6)
    assert flows[("cheap", "cheap", "elec")][:2] == pytest.approx([25.0, 0.0], abs=1e-6)
    assert flows[("peak", "peak", "elec")][:2] == pytest.approx([0.0, 59.75], abs=1e-6)


@pytest.mark.solver
def test_r1_time_varying_efficiency(tmp_path_factory) -> None:
    """rte [0.81, 0.64]: eta [0.9, 0.8]; F 22.5 stays (D46: a time-varying efficiency only changes the input draw).
    t1: charge 22.5, draw 25.  t2:
    discharge at elec d <= 20 and from the storage d / 0.8 <= 22.5, so d = 18; peak 62; cost 250 + 6200 = 6450."""
    step = _r1(tmp_path_factory, "r1_tv", round_trip_efficiency=_short_map([0.81, 0.64]))
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")][:2] == pytest.approx([22.5, 0.0], abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")][:2] == pytest.approx([0.0, 18.0], abs=1e-6)
    assert flows[("peak", "peak", "elec")][:2] == pytest.approx([0.0, 62.0], abs=1e-6)
    k = _obj(_r1(tmp_path_factory, "r1_combined_limit", charge_discharge_method="combined_limit")) / 6225.0
    assert _obj(step) == pytest.approx(k * 6450.0, rel=1e-9)


# ── R2: charging and discharging at once ─────────────────────────────────────────────────────────────────────────
#
# One step; elec inflow +10, no unit, so the surplus is spilled at penalty_down 10 000 unless the storage burns it.
# S full (start 1.0, E 100, F 22.5).  The state cannot rise: d >= 0.9 c; the burnt energy is c / 0.9 - d, so the
# spill is 10 - c (1 / 0.9 - 0.9) at d = 0.9 c.
#   simultaneous_allowed: c 22.5, d 20.25: spill 10 + 20.25 - 25 = 5.25.
#   combined_limit: c + d <= 22.5 -> c = 22.5 / 1.9, d = 0.9 c: spill 10 - (22.5 / 1.9)(1 / 0.9 - 0.9) = 7.5.
#   exclusive_mip, charge_only, discharge_only: no burning, spill 10.

R2_SPILL = {"simultaneous_allowed": 5.25, "combined_limit": 7.5, "exclusive_mip": 10.0, "charge_only": 10.0,
            "discharge_only": 10.0}


def _r2(tmp_path_factory, method: str):
    return _run(tmp_path_factory, _base(1, [10.0], peak=False),
                _round_trip(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0,
                            storage_state_start=1.0, charge_discharge_method=method), f"r2_{method}")


@pytest.mark.solver
@pytest.mark.parametrize("method", list(R2_SPILL))
def test_r2_simultaneous_charge_and_discharge(tmp_path_factory, method) -> None:
    step = _r2(tmp_path_factory, method)
    assert _value(step, "vq_state_down", n="elec")[0] == pytest.approx(R2_SPILL[method], abs=1e-6)


# ── R3: investment ties ──────────────────────────────────────────────────────────────────────────────────────────
#
# Eight steps; cheap free (no cost here: availability 1 in t1-t4 only, its cost is 10 but the penalty is 10 000);
# elec -10 in t5-t8 and nothing else supplies it.  No existing storage; invest_no_limit.  The storage must hold
# 40 / 0.9 = 44.44 MWh and charge it in 4 h, so 11.11 MW into the storage, above the 10 MW discharge.
#   E 100, F 100, both invest costs: separate, E 44.44, F 11.11.
#   E 100, F 100, only invest_cost_energy: tied, count max(0.4444, 0.1111) = 0.4444: E 44.44, F 44.44.
#   E 100, F 100, only invest_cost_flow: tied (D48: an energy part without invest cost ties every part; the plant
#   is priced by the flow cost): E 44.44, F 44.44.
#   E 100, F 100, no invest cost, fixed costs on both parts: tied (fixed costs do not decide the tie): E 44.44,
#   F 44.44.

R3_BASE = dict(steps=8, inflow=[0.0] * 4 + [-10.0] * 4, cheap_avail=[1.0] * 4 + [0.0] * 4, peak=False, invest=True)
R3_CASES = {
    "separate": (dict(unit_size_energy=100.0, unit_size_flow=100.0, invest_cost_energy=1.0, invest_cost_flow=1.0),
                 400.0 / 9.0, 100.0 / 9.0),
    "tied_one_cost": (dict(unit_size_energy=100.0, unit_size_flow=100.0, invest_cost_energy=1.0),
                      400.0 / 9.0, 400.0 / 9.0),
    "tied_flow_cost": (dict(unit_size_energy=100.0, unit_size_flow=100.0, invest_cost_flow=1.0),
                       400.0 / 9.0, 400.0 / 9.0),
    "tied_fixed_costs": (dict(unit_size_energy=100.0, unit_size_flow=100.0, fixed_cost_energy=1.0,
                              fixed_cost_flow=1.0), 400.0 / 9.0, 400.0 / 9.0),
}


def _capacity(step, var: str, col: str, name: str, size: float) -> float:
    rows = _value(step, var, **{col: name})
    return sum(rows) * size


@pytest.mark.solver
@pytest.mark.parametrize("case", list(R3_CASES))
def test_r3_investment_ties(tmp_path_factory, case) -> None:
    params, energy, flow = R3_CASES[case]
    step = _run(tmp_path_factory, _base(**R3_BASE),
                _round_trip(invest_method="invest_no_limit", lifetime_technical=20.0, **params), f"r3_{case}")
    e_size = params["unit_size_energy"]
    f_size = params["unit_size_flow"]
    assert _capacity(step, "v_invest_n", "n", "S|state", e_size) == pytest.approx(energy, rel=1e-6)
    assert _capacity(step, "v_invest_p", "p", "S|flow", f_size) == pytest.approx(flow, rel=1e-6)


def test_r3_the_tie_is_reported() -> None:
    """The validator note says which tie rule applies (D48): an energy part without invest cost ties every part;
    with one, the flow is separate only with its own invest cost.  Fixed costs do not decide."""
    from flextool.engine.input._storage_view import investment_tie

    assert investment_tie({"invest_cost_energy": 1.0}) == (True, "no invest_cost_flow: the flow follows the energy")
    assert investment_tie({"invest_cost_flow": 1.0}) == (
        True, "no invest_cost_energy: one plant, priced by invest_cost_flow")
    assert investment_tie({}) == (True, "no invest cost: one plant")
    assert investment_tie({"fixed_cost_energy": 1.0, "fixed_cost_flow": 1.0}) == (True, "no invest cost: one plant")
    assert investment_tie({"invest_cost_energy": 1.0, "invest_cost_flow": 2.0}) == (
        False, "invest_cost_energy and invest_cost_flow: each part on its own")


# ── R4: retirement ───────────────────────────────────────────────────────────────────────────────────────────────
#
# R3's load; one existing unit E 100, F 100, retire_no_limit, fixed costs on both parts.  It needs E 44.44 and
# F 11.11:
#   both invest costs (separate): retire E 55.56 and F 88.89 independently;
#   only invest_cost_energy (tied): retire 0.5556 of the unit, E 44.44 and F 44.44 stay;
#   only invest_cost_flow (tied, D48): the same (D21: one retirement for a tied plant).

R4_CASES = {"separate": (dict(invest_cost_energy=1.0, invest_cost_flow=1.0), 500.0 / 9.0, 800.0 / 9.0),
            "tied": (dict(invest_cost_energy=1.0), 500.0 / 9.0, 500.0 / 9.0),
            "tied_flow_cost": (dict(invest_cost_flow=1.0), 500.0 / 9.0, 500.0 / 9.0)}


@pytest.mark.solver
@pytest.mark.parametrize("case", list(R4_CASES))
def test_r4_retirement(tmp_path_factory, case) -> None:
    params, energy, flow = R4_CASES[case]
    step = _run(tmp_path_factory, _base(**R3_BASE),
                _round_trip(invest_method="retire_no_limit", unit_size_energy=100.0, unit_size_flow=100.0,
                            number_of_existing_storages=1.0, fixed_cost_energy=1.0, fixed_cost_flow=1.0,
                            lifetime_technical=20.0, **params), f"r4_{case}")
    assert _capacity(step, "v_divest_n", "n", "S|state", 100.0) == pytest.approx(energy, rel=1e-6)
    assert _capacity(step, "v_divest_p", "p", "S|flow", 100.0) == pytest.approx(flow, rel=1e-6)


# ── R7: the sizing example of the Storages reference (D46) ──────────────────────────────────────────────────────
#
# E 400 MWh, F 100 MW, round_trip_efficiency 0.9025 (eta 0.95).  F is measured at the output of each direction.
#   Discharge: full at the start, elec -200 per step, peak 200 MW.  100 MW reaches elec and 100 / 0.95 = 105.263 MWh
#   leaves the storage per step; after three steps 400 - 315.789 = 84.211 MWh are left, giving 80 at elec in t4
#   (empty after 400 / 105.263 = 3.8 h).  Peak [100, 100, 100, 120, 200].
#   Charge: empty at the start, cheap only in t1-t4, elec [0] * 4 + [-95] * 4.  The storage charges 100 per step
#   (drawing 105.263 from elec: cheap 105.263) and is full after 4 h; t5-t8 it gives 95 at elec, drawing 100.

DOC_ETA = 0.95
DOC_SIZES = dict(unit_size_energy=400.0, unit_size_flow=100.0, number_of_existing_storages=1.0,
                 round_trip_efficiency=DOC_ETA * DOC_ETA)


@pytest.mark.solver
def test_r7_docs_example_discharge(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(5, [-200.0] * 5),
                _round_trip(storage_state_start=1.0, **DOC_SIZES), "r7_discharge")
    flows = _flows(step)
    assert flows[("S|flow", "S|state", "elec")][:5] == pytest.approx([100.0, 100.0, 100.0, 80.0, 0.0], abs=1e-6)
    assert flows[("peak", "peak", "elec")][:5] == pytest.approx([100.0, 100.0, 100.0, 120.0, 200.0], abs=1e-6)
    size = float(utf8(step.flex_data.p_state_unitsize.frame).filter(pl.col("n") == "S|state")["value"][0])
    assert [v * size for v in _value(step, "v_state", n="S|state")[:4]] == pytest.approx(
        [400.0 - 100.0 / DOC_ETA, 400.0 - 200.0 / DOC_ETA, 400.0 - 300.0 / DOC_ETA, 0.0], abs=1e-4)


@pytest.mark.solver
def test_r7_docs_example_charge(tmp_path_factory) -> None:
    step = _run(tmp_path_factory, _base(8, [0.0] * 4 + [-95.0] * 4, cheap_avail=[1.0] * 4 + [0.0] * 4),
                _round_trip(**DOC_SIZES), "r7_charge")
    flows = _flows(step)
    assert flows[("S|flow", "elec", "S|state")][:8] == pytest.approx([100.0] * 4 + [0.0] * 4, abs=1e-6)
    assert flows[("cheap", "cheap", "elec")][:4] == pytest.approx([100.0 / DOC_ETA] * 4, abs=1e-6)
    assert flows[("S|flow", "S|state", "elec")][4:8] == pytest.approx([95.0] * 4, abs=1e-6)
    assert flows.get(("peak", "peak", "elec"), [0.0] * 8)[:8] == pytest.approx([0.0] * 8, abs=1e-6)


# ── R5: inflow and the one-sided slack ───────────────────────────────────────────────────────────────────────────
#
# discharge_only, E 100, F 5, full at the start, inflow +10 per step into the storage; elec -20, met by peak.  The
# storage discharges 5 at elec (5 / 0.9 = 5.556 from the storage) and spills 10 - 5.556 = 4.444 per step, the
# least that keeps it within 100 MWh.  penalty_down 1 CUR/MWh (the default 0 would make spilling the whole content
# free in the last step, whose end state is free).  Only positive inflow: a down slack and no up slack.


def _r5(tmp_path_factory):
    return _run(tmp_path_factory, _base(2, [-20.0, -20.0]),
                _round_trip(unit_size_energy=100.0, unit_size_flow=5.0, number_of_existing_storages=1.0,
                            storage_state_start=1.0, charge_discharge_method="discharge_only",
                            inflow=_tmap([10.0, 10.0]), penalty_down=1.0), "r5")


@pytest.mark.solver
def test_r5_inflow_spills_on_the_down_slack_only(tmp_path_factory) -> None:
    step = _r5(tmp_path_factory)
    assert _value(step, "vq_state_down", n="S|state")[:2] == pytest.approx([10.0 - 5.0 / ETA] * 2, abs=1e-6)
    assert _value(step, "vq_state_up", n="S|state") == []
    assert _flows(step)[("S|flow", "S|state", "elec")][:2] == pytest.approx([5.0, 5.0], abs=1e-6)


@pytest.mark.solver
def test_r1_storage_without_inflow_has_no_slack(tmp_path_factory) -> None:
    step = _r1(tmp_path_factory, "r1_combined_limit", charge_discharge_method="combined_limit")
    assert _value(step, "vq_state_up", n="S|state") == [] and _value(step, "vq_state_down", n="S|state") == []


# ── R6: which flows pay other_operational_cost ───────────────────────────────────────────────────────────────────
#
# R1 with other_operational_cost 2 CUR/MWh: discharge 20.25 at elec pays 40.5, the charge 22.5 into the storage
# pays 45, both 85.5, none 0.  The flows stay those of R1.

R6_EXTRA = {"discharge_only": 40.5, "charge_only": 45.0, "both_directions": 85.5, "none": 0.0}


@pytest.mark.solver
@pytest.mark.parametrize("method", list(R6_EXTRA))
def test_r6_cost_direction(tmp_path_factory, method) -> None:
    base = _r1(tmp_path_factory, "r1_combined_limit", charge_discharge_method="combined_limit")
    k = _obj(base) / 6225.0
    step = _r1(tmp_path_factory, f"r6_{method}", other_operational_cost=2.0, other_operational_cost_method=method)
    assert _obj(step) == pytest.approx(k * (6225.0 + R6_EXTRA[method]), rel=1e-9)


# ── twins: round_trip == node_is_the_storage + a connection ──────────────────────────────────────────────────────
#
# The same LP up to entity names (which reorder rows and columns); every case has a unique optimum, so the objectives
# agree to 1e-9 relative and the flows to 1e-7 (HiGHS's primal feasibility tolerance).

TWINS = {
    "r1_simultaneous": (_base(**R1_BASE), dict(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0,
                                               charge_discharge_method="simultaneous_allowed"),
                        dict(energy=100.0, flow=22.5, storage_state_start=0.0)),
    "r1_exclusive": (_base(**R1_BASE), dict(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0,
                                            charge_discharge_method="exclusive_mip"),
                     dict(energy=100.0, flow=22.5, transfer="exact", storage_state_start=0.0)),
    "r2_charge_only": (_base(1, [10.0], peak=False),
                       dict(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0,
                            storage_state_start=1.0, charge_discharge_method="charge_only"),
                       dict(energy=100.0, flow=22.5, transfer="unidirectional", storage_state_start=1.0)),
    "r1_discharge_only": (_base(**R1_BASE), dict(unit_size_energy=100.0, unit_size_flow=22.5,
                                                 number_of_existing_storages=1.0, storage_state_start=0.5,
                                                 charge_discharge_method="discharge_only"),
                          dict(energy=100.0, flow=22.5, transfer="unidirectional", swap=True,
                               storage_state_start=0.5)),
    "r3_separate": (_base(**R3_BASE), dict(unit_size_energy=100.0, unit_size_flow=100.0, invest_cost_energy=1.0,
                                           invest_cost_flow=1.0, invest_method="invest_no_limit",
                                           lifetime_technical=20.0, charge_discharge_method="simultaneous_allowed"),
                    dict(energy=100.0, flow=100.0, count=None, invest_cost_energy=1.0, invest_method="invest_no_limit",
                         lifetime_technical=20.0, storage_state_start=0.0,
                         connection=dict(invest_cost=1.0, invest_method="invest_no_limit", lifetime_technical=20.0))),
    "r6_both": (_base(**R1_BASE), dict(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0,
                                       charge_discharge_method="simultaneous_allowed", other_operational_cost=2.0,
                                       other_operational_cost_method="both_directions"),
                dict(energy=100.0, flow=22.5, storage_state_start=0.0, connection=dict(other_operational_cost=2.0))),
}


def _twin_parts(spec: dict):
    spec = dict(spec)
    if spec.get("count", 1.0) is None:
        spec.pop("count")
        ents, vals = _twin(count=0.0, **spec)
        return ents, [v for v in vals if not (v[0] == "connection" and v[2] == "existing")]
    return _twin(**spec)


@pytest.mark.solver
@pytest.mark.parametrize("case", list(TWINS))
def test_twin_of_node_is_the_storage_and_a_connection(tmp_path_factory, case) -> None:
    base, built_in, twin = TWINS[case]
    if "storage_state_start" not in built_in:
        built_in = {**built_in, "storage_state_start": 0.0}
    a = _run(tmp_path_factory, base, _round_trip(**built_in), f"tw_{case}_a")
    b = _run(tmp_path_factory, base, _twin_parts(twin), f"tw_{case}_b")
    assert _obj(a) == pytest.approx(_obj(b), rel=1e-9)
    names = {"S|flow": "link", "S|state": "bat"}
    fa, fb = _flows(a), _flows(b)
    mapped = {tuple(names.get(x, x) for x in key): v for key, v in fa.items()}
    for key, values in fb.items():
        assert mapped.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key
    for key, values in mapped.items():
        assert fb.get(key, [0.0] * len(values)) == pytest.approx(values, abs=1e-7), key


# ── guards (the storage view; a pure function) ───────────────────────────────────────────────────────────────────


def _spine_time_map(values: list[float]):
    from spinedb_api import Map

    return Map([STEPS[i] for i in range(len(values))], list(values), index_name="time")


def _view(build, **params):
    params = {"unit_size_energy": 100.0, **params}
    values = {name: {"S": v} for name, v in params.items() if v is not None}
    return build(storages=["S"], links=[("S", "elec")], methods={"S": "round_trip"},
                 node_types={"elec": "balance"}, unit_sizes=values.get("unit_size_energy", {}),
                 values=values, defaults={}, entity_names=set(), warn=False)


@pytest.mark.parametrize(("params", "match"), [
    (dict(unit_size_flow=None), "no unit_size_flow above 0"),
    (dict(unit_size_energy=None, unit_size_flow=10.0), "no unit_size_energy above 0"),
    (dict(unit_size_flow=-1.0), "no unit_size_flow above 0"),
    (dict(unit_size_flow=10.0, round_trip_efficiency=1.2), r"round_trip_efficiency .* \(0, 1\]"),
])
def test_guards(params, match) -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.engine.input._storage_view import build_storage_view

    with pytest.raises(FlexToolConfigError, match=match):
        _view(build_storage_view, **params)


def test_built_in_parameter_on_node_is_the_storage_is_an_error() -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.engine.input._storage_view import build_storage_view

    with pytest.raises(FlexToolConfigError, match="storage S .*node_is_the_storage.*unit_size_flow"):
        build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": "node_is_the_storage"},
                           node_types={"elec": "balance"}, unit_sizes={"S": 100.0},
                           values={"unit_size_flow": {"S": 10.0}}, defaults={}, entity_names=set(), warn=False)


def test_an_internal_name_taken_by_a_user_entity_is_an_error() -> None:
    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.engine.input._storage_view import build_storage_view

    with pytest.raises(FlexToolConfigError, match=r"S\|state"):
        build_storage_view(storages=["S"], links=[("S", "elec")], methods={"S": "round_trip"},
                           node_types={"elec": "balance"}, unit_sizes={"S": 100.0},
                           values={"unit_size_flow": {"S": 22.5}}, defaults={}, entity_names={"S|state"}, warn=False)


def test_sizes_and_availability_of_a_time_varying_efficiency() -> None:
    """E 100, F 22.5, rte [0.81, 0.64]: the connection's unit size is F (D46: the flow size is measured at the output
    and does not vary), its efficiency eta = [0.9, 0.8], its availability availability_flow 0.5 as given."""
    from flextool.engine.input._storage_view import build_storage_view

    part = _view(build_storage_view, unit_size_flow=22.5, round_trip_efficiency=_spine_time_map([0.81, 0.64]),
                 availability_flow=0.5).built_in["S"]
    assert part.connection_values["virtual_unitsize"] == pytest.approx(22.5)
    eff = part.connection_values["efficiency"]
    assert list(eff.indexes) == STEPS[:2] and eff.index_name == "time"
    assert list(eff.values) == pytest.approx([0.9, 0.8])
    assert part.connection_values["availability"] == 0.5
    assert math.isclose(part.unit_size_energy, 100.0) and math.isclose(part.flow_ref, 22.5)


def test_a_built_in_storage_in_a_structural_group_is_refused(tmp_path_factory) -> None:
    """The node of a built-in storage in a group with include_stochastics: the internal state node would have to be
    in the group too, which this FlexTool does not do yet, so the run stops with an error naming the storage and
    the group."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.input._solve_state import FlexToolConfigError
    from tests.engine._unit_db import make_db

    base = _base(**R1_BASE)
    part = _round_trip(unit_size_energy=100.0, unit_size_flow=22.5, number_of_existing_storages=1.0)
    entities = base[0] + part[0] + [["group", "g_stoch", None], ["group__node", ["g_stoch", "elec"], None]]
    values = base[1] + part[1] + [["group", "g_stoch", "include_stochastics", b64("yes", "str")]]
    url, scen = make_db(tmp_path_factory, alt="grp", values=values, base_chain=["init"], entities=entities)
    with pytest.raises(FlexToolConfigError, match="storage S .*group g_stoch with include_stochastics"):
        run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("grp_w"))
