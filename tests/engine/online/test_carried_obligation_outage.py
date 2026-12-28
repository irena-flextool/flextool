"""Obligations carried in from an earlier solve yield to an outage that solve did not see (fix (a), W-0592).

Where min_load > 0 and availability · κ < min_load (κ the summed max_share_of_capacity of the unit's output measure),
min load (≥ min_load · online) against the built capacity derated by availability (≤ κ · availability · existing)
allows at most N = κ · availability · existing / min_load units online (0 where κ < min_load: the online capacity
≤ κ · online leaves only online = 0) — ``_mintime.online_limit_cells``; B = the steps where a carried obligation
exceeds N (``cells_over_limit``).  (a1) the carried minimum up-time ends at the first step of B it reaches and does
not resume; (a2) a realization pin above N drops the pins of that unit from there on; (a3) the carried ramp-down of
a unit without online variables asks at most its output ceiling.  Inside a solve an outage it sees is obeyed.

Hand-derived oracles (``tests.json``: ``coal_plant`` one 500 MW unit, ``dispatch_fullYear_roll`` cut to p2020):

* T-a1u: chain t21..t28 (1 h), one start-up with hours_to_end 2, L = 8: the carry covers elapsed + 2 < 8, so
  t21..t26 (elapsed 0..5); with t25 in B only t21..t24, also where t26 is available again.
The rolling cases T-a1, T-a1x, T-a1r and T-a3 are systems side by side (:func:`_system`): a unit with a town of its own
that asks for power until the outage and for nothing during it, so that whatever the unit does then, it is made to (a
surplus costs 800 CUR/MWh, a shortage 5 000).  Beside each stands its twin without an outage, whose obligation stays.

* T-a1 oA (integer, 500 MW, horizon = jump = 4 h, min_uptime 6 h, outage t0005-08): 300 MW from t0003 start the unit
  there; roll 0 sees no outage.  The carry (t0003 + 6 h → t0008) keeps the twin online over roll 1 and meets the
  outage at its first step: the unit is offline over t0005-08.  oB (horizon 8 h, jump 4 h, min_uptime 8 h, outage
  t0013-18; integer and linear): 300 MW at t0007 and 500 at t0008 start one unit in all in roll 1 (t0005-12), some of
  the linear one's part s8 at t0008.  Roll 2 (t0009-16) keeps the unit online at t0009-12; the twin also at t0013-14,
  and s8 of it at t0015 (t0008 + 8 h); the unit with the outage has 0 from t0013.
* T-a2: two ``integer`` peakers of 100 MW in the group ``fix_in_uc`` whose units online the stochastic stage of
  ``stoch_t0_commit``'s market design fixes (10 and 20 €/MWh, min_load 0.5), demand 150 MW at t1-t3, balance
  penalties 10 000 €/MWh.  Every forecast sees both available: cheap 100 + dear 50, both online (1, 1, 1): the
  fixes.  The realized branch has the cheap one unavailable at t2: the realization stage lowers that fix to what the
  step allows (availability 0 × 1 unit = 0; a market fix yields to the stage's data, W-0599) and keeps the others:
  cheap (1, 0, 1), dear (1, 1, 1), and its units online are the fixes.
* T-a2p (6 h, both peakers min_uptime 4 h): demand 80 MW at t1, 150 MW at t2-t6.  Every forecast: cheap alone at t1
  (80 ≥ its min load 50; the dear one at min load would leave the cheap one 30 < 50), both online at t2-t6: fixes
  cheap (1, 1, 1, 1, 1, 1), dear (0, 1, 1, 1, 1, 1), the dear one started at t2.  Realized: the cheap one unavailable
  at t5-t6, the dear one at t4.  Each fix at an unavailable step is lowered to 0 and the rest kept: cheap
  (1, 1, 1, 1, 0, 0), dear (0, 1, 1, 0, 1, 1).  The dear one's start-up at t2 would need it online t2-t5, but a
  market stage has no minimum up-time row whose steps are all fixed (the fixes decide them), so the lowered fixes
  are feasible and the units online equal them.
* T-a3: no online variables, ramp_speed_down 0.002 / min (ρ̄ = 0.12 of capacity per 1 h step), horizon = jump =
  4 h, 166 of 500 MW until t0004, outage t0005-08.  Roll 0 ends at 0.332; the carried down row asks flow(t0005) ≥
  0.332 − 0.12 = 0.212 (the twin's flow).  Availability 0: the row's flow is capped at min(0.332, 0 + 0.12), so
  flow(t0005) = 0.  Availability 0.1: maxFlow's ceiling U = 0.1, cap U + ρ̄ = 0.22 < 0.332, so the row asks
  flow ≥ 0.22 − 0.12 = 0.1 = U.  Availability 0.25: U + ρ̄ = 0.37 ≥ 0.332, no cap and no note: 0.212.
* T-a4: one W-0592 line per run, naming the units that yield (the cut also repeats in the next roll).
* T-a1x (indirect, extraction CHP, one unit of 1000 MW: max_share_of_capacity heat 1.0, power 0.8, Σ = 1.8): min_load
  0.5, min_uptime 100 h, start-up cost 10 (so no more starts than the heat needs), horizon = jump = 4 h.  Heat of 200,
  350 and 500 MW from t0003, t0005 and t0009 starts 0.2, 0.15 and 0.15 units: 0.5 are carried into roll 3 (t0013-16),
  which asks for no heat; roll 4 asks for 500 MW again.  maxOutputSum caps heat + power at a · existing = a, so
  0.5 · online ≤ a: N = 2a units online (κ = min(1.8, 1) = 1).  a = 0.3 from t0013: N = 0.6 holds the carry (with
  κ = 0.8 it would be 0.48), 0.5 stay online.  a = 0.1, on a unit with 0.6 of that heat and 0.3 units carried: N = 0.2
  is below 0.3 (with κ = 1.8 it would be 0.36), so the carry ends at t0013 (else roll 3 is infeasible).
* T-a1r: a = 0 at t0013-16 only.  Roll 3 is offline, so roll 4 carries ĉ = 0 units online in.  It rebuilds the carry from
  the history: the start-ups before t0013 lie within 100 h, so uncapped it would ask online ≥ 0.5 at t0017 with
  online(t0016) = 0 and no shut-down below 0 (infeasible).  Capped by ĉ = 0 it is 0: no carried row, and the 0.5 units
  online at t0017 start there.  The unit without an outage has 0.5 online throughout, and the cap changes nothing of it.
* T-a1c (coarse, ``lh2_three_region`` ``liquefier_A`` with 24-h coarse steps, rolling 72 / 36 h, min_load 0.5,
  min_uptime 96 h): availability 0 at the single hour t0080 only.  The coarse rows read the step means: the step
  t0073-96 has mean availability 23/24 ≥ 0.5, so no step of the unit is blocked and nothing yields — the run solves as
  without fix (a) (no W-0592, roll 2 keeps its carry at every step).
* T-a2r: T-a2 under ``reduce_unit_detail_method integers_min_limits`` (startup_cost 1 keeps the online variables):
  the level drops min_load, so the pinned cheap peaker can be online at t2 with output 0: nothing yields, the
  realization keeps all six pins and the cheap peaker online (1, 1, 1).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from polar_high import Param

from tests._support.coded_warnings import capture_coded
from tests.db_utils import named_apart, new_db, scenario_chain
from tests.engine._unit_db import TIMESTEPS, b64, make_db, utf8

FLEXTOOL_ROOT = Path(__file__).resolve().parents[3]
T0_FIXTURE = FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_t0_commit.json"
ROLL = "dispatch_fullYear_roll"


# ─── T-a1u: the carry cut on a hand-built chain ─────────────────────────────


def _chain(steps: list[tuple[str, str]], links: list[tuple[tuple[str, str], tuple[str, str]]]):
    dt = pl.DataFrame({"d": [d for d, _ in steps], "t": [t for _, t in steps], "step_duration": [1.0] * len(steps)})
    link = pl.DataFrame({"d": [a[0] for a, _ in links], "t": [a[1] for a, _ in links],
                         "d_previous": [b[0] for _, b in links], "t_previous": [b[1] for _, b in links]})
    return dt, link


def _carry(dt, link, roots, blocked, cut=None):
    from flextool.engine.preprocess.params._mintime import cut_at_blocked, mintime_roll_carry

    carry = pl.DataFrame({"d": [d for d, _ in roots], "t": [t for _, t in roots],
                          "d_previous": ["p"] * len(roots), "t_previous": ["t20"] * len(roots)})
    # A start-up at t19 (2 h from its start to the end of the carried step t20).
    history = pl.DataFrame({"p": ["u", "u"], "d": ["p", "p"], "t": ["t19", "t20"], "startup": [1.0, 0.0],
                            "shutdown": [0.0, 0.0], "duration": [1.0, 1.0], "hours_to_end": [2.0, 1.0]})
    b = None if blocked is None else pl.DataFrame({"p": ["u"] * len(blocked), "d": [d for d, _ in blocked],
                                                     "t": [t for _, t in blocked]})
    out = cut_at_blocked(mintime_roll_carry(dt, None, link, carry, history, [("u", 8.0)], "startup"),
                               b, dt, None, link, 8.0, cut)
    return [] if out is None else [(r["d"], r["t"]) for r in out.sort("d", "t").iter_rows(named=True)]


def test_t_a1u_carry_ends_at_the_first_blocked_step() -> None:
    steps = [("p", f"t{i}") for i in range(21, 29)]
    dt, link = _chain(steps, list(zip(steps[1:], steps[:-1])))
    assert _carry(dt, link, steps[:1], None) == steps[:6]
    cut: list = []
    assert _carry(dt, link, steps[:1], [("p", "t25")], cut) == steps[:4]
    assert cut == [("u", "p", "t25")]
    # A later blocked step changes nothing more; the cut does not resume at t26 although it is available.
    assert _carry(dt, link, steps[:1], [("p", "t25"), ("p", "t27")]) == steps[:4]


def test_t_a1u_cut_follows_its_branch() -> None:
    """Two forecast branches a, b from one root step: an outage on branch a ends only a's carry."""
    a = [("a", f"t{i}") for i in range(21, 25)]
    b = [("b", f"t{i}") for i in range(21, 25)]
    dt, link = _chain(a + b, list(zip(a[1:], a[:-1])) + list(zip(b[1:], b[:-1])))
    got = _carry(dt, link, [a[0], b[0]], [("a", "t23")])
    assert got == a[:2] + b


# ─── T-a1b: the limit cells ─────────────────────────────────────────────────


def _count(units: dict[str, float]) -> Param:
    return Param(("p", "d"), pl.DataFrame({"p": list(units), "d": ["p"] * len(units), "value": list(units.values())}))


def test_t_a1b_limit_cells_boundary() -> None:
    """The most units online N (``online_limit_cells``), all units online (linear), N = κ · av · count / min_load
    where min_load > 0 and av · κ < min_load:
    u: 2 units, min_load 0.5, availability 0.4 at t1 (N = 0.4 · 2 / 0.5 = 1.6) and 0.6 at t2 (no row: 0.6 ≥ 0.5);
    z: availability 0 and min_load 0 (no row: online at zero output is feasible); k: max_share_of_capacity 0.4 <
    min_load 0.5: N = 0 at t1 (availability 0.9) and t2 (availability 1); w: availability not authored (1), min_load
    0.5 (no row); x: indirect with two outputs of max_share_of_capacity 1.0 (Σ 2, κ = min(2, 1) = 1), one unit,
    availability 0.4 at t1 (N = 0.8, although 2 · 0.4 ≥ 0.5) and 0.6 at t2 (no row); n: availability 0.1, min_load
    0.5, but no existing_count value (no row).  An obligation of 1 unit exceeds N at k t1, k t2 and x t1 only
    (u: 1 ≤ 1.6); one within 1e-9 of N does not."""
    from flextool.engine.preprocess.params._mintime import cells_over_limit, online_limit_cells

    units = ["u", "z", "k", "w", "x", "n"]
    dt = pl.DataFrame({"d": ["p"] * 2, "t": ["t1", "t2"]})
    cells = [(p, t) for p in units for t in ("t1", "t2")]
    ml = {"u": 0.5, "z": 0.0, "k": 0.5, "w": 0.5, "x": 0.5, "n": 0.5}
    av = {("u", "t1"): 0.4, ("u", "t2"): 0.6, ("z", "t1"): 0.0, ("z", "t2"): 0.0, ("k", "t1"): 0.9, ("k", "t2"): 1.0,
          ("x", "t1"): 0.4, ("x", "t2"): 0.6, ("n", "t1"): 0.1, ("n", "t2"): 0.1}
    direct = ["u", "z", "k", "w", "n"]
    pss = pl.DataFrame({"p": [*direct, "x", "x", "x"], "source": [*direct, "f", "x", "x"],
                        "sink": ["n"] * len(direct) + ["x", "h", "e"]})
    d = SimpleNamespace(
        dt=dt,
        process_online_linear=pl.DataFrame({"p": units}), process_online_integer=None,
        p_process_existing_count=_count({"u": 2.0, "z": 1.0, "k": 1.0, "w": 1.0, "x": 1.0}),
        p_min_load=Param(("p", "d", "t"), pl.DataFrame({"p": [p for p, _ in cells], "d": ["p"] * len(cells),
                                                         "t": [t for _, t in cells],
                                                         "value": [ml[p] for p, _ in cells]})),
        p_process_availability=Param(("p", "d", "t"), pl.DataFrame(
            {"p": [p for p, _ in av], "d": ["p"] * len(av), "t": [t for _, t in av], "value": list(av.values())})),
        p_arc_max_cap_coef=Param(("p", "source", "sink"),
                                 pl.DataFrame({"p": ["k", "x", "x"], "source": ["k", "x", "x"], "sink": ["n", "h", "e"],
                                               "value": [0.4, 1.0, 1.0]})),
        process_source_sink=pss, process_unit=pl.DataFrame({"p": units}), process_minload=None,
        process_indirect=pl.DataFrame({"p": ["x"]}),
        process_output_flows=pl.DataFrame({"p": ["x", "x"], "source": ["x", "x"], "sink": ["h", "e"]}),
        process_source_sink_uncapped=None)
    got = online_limit_cells(d)
    assert [(p, t) for p, _d, t, _c in got.rows()] == [("k", "t1"), ("k", "t2"), ("u", "t1"), ("x", "t1")]
    assert got["cap"].to_list() == pytest.approx([0.0, 0.0, 1.6, 0.8])
    one = pl.DataFrame({"p": [p for p, _ in cells], "d": ["p"] * len(cells), "t": [t for _, t in cells],
                        "value": [1.0] * len(cells)})
    assert cells_over_limit(one, got).rows() == [("k", "p", "t1"), ("k", "p", "t2"), ("x", "p", "t1")]
    at_cap = pl.DataFrame({"p": ["u", "x"], "d": ["p", "p"], "t": ["t1", "t1"], "value": [1.6 + 1e-9, 0.8 + 1e-9]})
    assert cells_over_limit(at_cap, got) is None


def test_t_a1b_coarse_unit_on_step_means() -> None:
    """Coarse units judged once per coarse step, at its first fine step, on the Δt-weighted means (w 0.5 each over
    t1-t2), one unit each, min_load 0.5: c1 availability (1.0, 0.0), mean 0.5 (no row, although t2 alone has
    availability 0); c2 (0.6, 0.2), mean 0.4: N = 0.4 / 0.5 = 0.8 at t1 (although t1 alone has no row); f, fine,
    (0.6, 0.2): N = 0.4 at t2.  An obligation of 0.5 exceeds N at f t2 only, one of 1 at c2 t1 and f t2."""
    from flextool.engine.preprocess.params._mintime import cells_over_limit, online_limit_cells

    units = ["c1", "c2", "f"]
    dt = pl.DataFrame({"d": ["p"] * 2, "t": ["t1", "t2"]})
    cells = [(p, t) for p in units for t in ("t1", "t2")]
    av = {("c1", "t1"): 1.0, ("c1", "t2"): 0.0, ("c2", "t1"): 0.6, ("c2", "t2"): 0.2, ("f", "t1"): 0.6,
          ("f", "t2"): 0.2}
    d = SimpleNamespace(
        dt=dt,
        process_online_linear=pl.DataFrame({"p": units}), process_online_integer=None,
        p_process_existing_count=_count({u: 1.0 for u in units}),
        p_min_load=Param(("p", "d", "t"), pl.DataFrame({"p": [p for p, _ in cells], "d": ["p"] * len(cells),
                                                         "t": [t for _, t in cells], "value": [0.5] * len(cells)})),
        p_process_availability=Param(("p", "d", "t"), pl.DataFrame(
            {"p": [p for p, _ in av], "d": ["p"] * len(av), "t": [t for _, t in av], "value": list(av.values())})),
        p_arc_max_cap_coef=None,
        process_source_sink=pl.DataFrame({"p": units, "source": units, "sink": ["n"] * 3}),
        process_unit=pl.DataFrame({"p": units}), process_minload=None, process_indirect=None,
        process_source_sink_uncapped=None,
        process_coarse_step=pl.DataFrame({"p": ["c1", "c1", "c2", "c2"], "d": ["p"] * 4,
                                          "b_first": ["t1"] * 4, "t": ["t1", "t2"] * 2, "w": [0.5] * 4}))
    got = online_limit_cells(d)
    assert [(p, t) for p, _d, t, _c in got.rows()] == [("c2", "t1"), ("f", "t2")]
    assert got["cap"].to_list() == pytest.approx([0.8, 0.4])

    def ob(v):
        return pl.DataFrame({"p": [p for p, _ in cells], "d": ["p"] * len(cells), "t": [t for _, t in cells],
                             "value": [v] * len(cells)})
    assert cells_over_limit(ob(0.5), got).rows() == [("f", "p", "t2")]
    assert cells_over_limit(ob(1.0), got).rows() == [("c2", "p", "t1"), ("f", "p", "t2")]


# ─── T-a1 / T-a3 / T-a4: rolling single-stage toys ──────────────────────────


def _over_time(values: dict[int, float], last: int = 0) -> list:
    """A time series over the timeline that takes the value of *values* from the hour of its key on."""
    now, series = last, []
    for i, t in enumerate(TIMESTEPS, start=1):
        now = values.get(i, now)
        series.append([t, float(now)])
    return b64({"index_type": "str", "index_name": "time", "data": series}, "map")


def _system(case: str, demand: dict[int, float], unit: dict, outage: dict[int, float] | None = None, *,
            chp: bool = False, ramp_down: float | None = None) -> tuple[list, list]:
    """The unit ``u_<case>`` (coal, 500 MW, efficiency 0.4; *chp*: 1000 MW of heat and power) and its ``town_<case>``, which
    asks for *demand* (hour: MW from then on); *unit* has further parameters, *outage* the availability from an hour on."""
    entities = [["unit", "u", None], ["node", "town", None], ["unit__inputNode", ["u", "coal_market"], None],
                ["unit__outputNode", ["u", "town"], None]]
    values = [["node", "town", "inflow", _over_time({t: -mw for t, mw in demand.items()})],
              ["unit", "u", "efficiency", b64(0.9 if chp else 0.4, "float")],
              ["unit", "u", "existing", b64(1000.0 if chp else 500.0, "float")]]
    for node in ("town", "power") if chp else ("town",):
        values += [["node", node, "node_type", b64("balance", "str")], ["node", node, "penalty_up", b64(5000.0, "float")],
                   ["node", node, "penalty_down", b64(800.0, "float")]]
    if chp:
        entities += [["node", "power", None], ["unit__outputNode", ["u", "power"], None]]
        values += [["unit__outputNode", ["u", node], p, b64(v, "float")] for node, share, coeff in (("town", 1.0, 0.2), ("power", 0.8, 2.0))
                   for p, v in (("max_share_of_capacity", share), ("conversion_flow_coeff", coeff))]
    if ramp_down is not None:
        values += [["unit__outputNode", ["u", "town"], p, v] for p, v in (
            ("ramp_method", b64("ramp_limit", "str")), ("ramp_speed_up", b64(1.0, "float")), ("ramp_speed_down", b64(ramp_down, "float")))]
    values += [["unit", "u", p, b64(v, "str" if isinstance(v, str) else "float")] for p, v in unit.items()]
    if outage:
        values.append(["unit", "u", "availability", _over_time(outage, 1)])
    return named_apart(f"_{case}", entities, values)


def _rolls(tmp_path_factory, alt: str, systems: list, *, horizon: float, rolls: int):
    """The rolls (jump 4 h) of the model of *systems*, each optimal, and its warnings."""
    from flextool.engine import run_chain_from_db

    values = [["solve", ROLL, "period_timeset", b64({"index_type": "str", "index_name": "period", "data": [["p2020", "fullYear"]]}, "map")],
              ["solve", ROLL, "realized_periods", b64({"value_type": "str", "data": ["p2020"]}, "array")],
              ["solve", ROLL, "rolling_solve_horizon", b64(horizon, "float")],
              ["solve", ROLL, "rolling_solve_jump", b64(4.0, "float")],
              ["solve", ROLL, "rolling_duration", b64(4.0 * rolls, "float")]]
    url, scen = make_db(tmp_path_factory, alt=alt, values=[*values, *(v for _e, vals in systems for v in vals)],
                        entities=[e for ents, _v in systems for e in ents], base_chain=["init", "west", "coal", "fullYear", ROLL])
    with capture_coded() as got:
        steps = run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"{alt}_w"), keep_solutions=True)
    assert len(steps) == rolls and all(s.solution.optimal for s in steps.values())
    return list(steps.values()), got


def _series(step, var: str, case: str) -> list[float]:
    """The values of *var* of the unit of *case* (its flow to the town), hour by hour."""
    df = utf8(step.solution.value(var)).filter(pl.col("p") == f"u_{case}")
    if "sink" in df.columns:
        df = df.filter(pl.col("sink") == f"town_{case}")
    return [round(v, 6) + 0.0 for v in df.sort("t")["value"]]


def _yields(got, units: dict[str, str]) -> None:
    """The run has one W-0592 line, which names exactly the units of *units*, each with its text."""
    assert sorted(got.names("W-0592")) == sorted(units)
    assert sum("[W-0592]" in line for line in got.lines()) == (1 if units else 0)
    for unit, text in units.items():
        assert text in got.detail("W-0592", unit), unit


UPTIME = dict(min_load=0.5, minimum_time_method="both", min_downtime=1.0, startup_cost=100.0)


@pytest.mark.solver
def test_t_a1_carried_min_uptime_ends_at_the_outage_of_a_next_roll(tmp_path_factory) -> None:
    """oA (module docstring): the outage starts with the roll."""
    unit = dict(UPTIME, min_uptime=6.0, startup_method="integer")
    rolls, got = _rolls(tmp_path_factory, "next_roll", [
        _system("cut", {3: 300.0, 5: 0.0}, unit, {5: 0.0, 9: 1.0}), _system("kept", {3: 300.0, 5: 0.0}, unit)], horizon=4.0, rolls=2)
    for case in ("cut", "kept"):
        assert _series(rolls[0], "v_online_integer", case) == [0.0, 0.0, 1.0, 1.0], case
        assert _series(rolls[0], "v_startup_integer", case) == [0.0, 0.0, 1.0, 0.0], case
    assert _series(rolls[1], "v_online_integer", "kept") == [1.0] * 4
    assert _series(rolls[1], "v_online_integer", "cut") == [0.0] * 4
    _yields(got, {"u_cut": "carried minimum up-time ends at step (p2020, t0005)"})


@pytest.fixture(scope="module")
def look_ahead(tmp_path_factory):
    systems = [_system(f"{kind}_{case}", {7: 300.0, 8: 500.0, 9: 0.0}, dict(UPTIME, min_uptime=8.0, startup_method=kind), outage)
               for kind in ("integer", "linear") for case, outage in (("cut", {13: 0.0, 19: 1.0}), ("kept", None))]
    return _rolls(tmp_path_factory, "look_ahead", systems, horizon=8.0, rolls=4)


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["integer", "linear"])
def test_t_a1_carried_min_uptime_ends_at_the_outage(look_ahead, kind) -> None:
    """oB (module docstring): the outage comes into sight in the look-ahead of the next roll."""
    rolls, got = look_ahead
    for case in ("cut", "kept"):
        starts = _series(rolls[1], f"v_startup_{kind}", f"{kind}_{case}")
        assert starts[2] > 0.0 and starts[2] + starts[3] == sum(starts) == pytest.approx(1.0, abs=1e-6), case
        late = starts[3] if case == "kept" else 0.0
        ahead = [1.0, 1.0, late, 0.0] if case == "kept" else [0.0] * 4
        assert _series(rolls[2], f"v_online_{kind}", f"{kind}_{case}") == pytest.approx([1.0] * 4 + ahead, abs=1e-6), case
    # T-a4: one note for the run (the carry of roll 3 is cut again, without a new line).
    _yields(got, {f"u_{k}_cut": "carried minimum up-time ends at step (p2020, t0013)" for k in ("integer", "linear")})


@pytest.mark.solver
def test_t_a3_carried_ramp_down_yields_to_the_outage(tmp_path_factory) -> None:
    levels = {"none": None, "0": 0.0, "10": 0.1, "25": 0.25}
    rolls, got = _rolls(tmp_path_factory, "ramps", [
        _system(case, {1: 166.0, 5: 0.0}, {}, None if level is None else {5: level, 9: 1.0}, ramp_down=0.002)
        for case, level in levels.items()], horizon=4.0, rolls=2)
    for case, flow in (("none", 0.212), ("0", 0.0), ("10", 0.1), ("25", 0.212)):
        assert _series(rolls[0], "v_flow", case) == [0.332] * 4, case
        assert _series(rolls[1], "v_flow", case)[0] == pytest.approx(flow, abs=1e-9), case
    _yields(got, {f"u_{case}": "carried ramp-down ends at step (p2020, t0005)" for case in ("0", "10")})


# ─── T-a2: the market fix yields to a realized-only outage ─────────────────

PARENT = "stoch_rd_uc_roll_0"     # the stochastic stage of the market design stoch_rd
SIBLING = "stoch_rd_dispatch_roll_0"  # its realization stage


def _stoch_series(per_branch: dict[str, list[float]]) -> list:
    return b64({"index_type": "str", "data": [
        [br, {"type": "map", "index_type": "str", "data": [["t0001", {"type": "map", "index_type": "str", "data": [
            [f"t000{i + 1}", v] for i, v in enumerate(vals)]}]]}] for br, vals in per_branch.items()]}, "map")


def _two_peakers(data: dict) -> None:
    """``stoch_t0_commit`` reshaped as the T-a2 model (module docstring)."""
    wind = {"wind", "wprof"}
    data["entities"] = [e for e in data["entities"]
                        if not (set(e[1] if isinstance(e[1], list) else [e[1]]) & wind)]
    # The cheap peaker reads its availability per branch (stochastic group stoch_g).
    data["entities"] += [["unit", "dear", None], ["unit__outputNode", ["dear", "elec"], None],
                         ["group__unit", ["stoch_g", "peaker"], None],
                         ["group__unit", ["fix_in_uc", "peaker"], None], ["group__unit", ["fix_in_uc", "dear"], None]]
    data["entity_alternatives"] = [e for e in data.get("entity_alternatives", []) if not (set(e[1]) & wind)]
    data["entity_alternatives"] += [["unit", ["dear"], "base", True]]
    drop = {"invest_method", "invest_cost", "invest_max_total", "lifetime_technical", "discount_rate",
            "startup_cost", "existing", "virtual_unitsize", "startup_method", "min_uptime", "min_downtime",
            "minimum_time_method", "efficiency", "min_load"}
    keep = [r for r in data["parameter_values"]
            if not (set(r[1] if isinstance(r[1], list) else [r[1]]) & wind) and not (r[1] == "peaker" and r[2] in drop)]
    for r in keep:
        if r[1] == "elec" and r[2] == "inflow":
            r[3] = b64({"index_type": "str", "data": [["t0001", -150.0], ["t0002", -150.0], ["t0003", -150.0]]},
                       "map")
    for u, cost in (("peaker", 10.0), ("dear", 20.0)):
        keep += [["unit", u, "existing", b64(1.0, "float"), "base"],
                 ["unit", u, "virtual_unitsize", b64(100.0, "float"), "base"],
                 ["unit", u, "efficiency", b64(1.0, "float"), "base"],
                 ["unit", u, "min_load", b64(0.5, "float"), "base"],
                 ["unit", u, "startup_method", b64("integer", "str"), "base"]]
        if u == "dear":
            keep.append(["unit__outputNode", ["dear", "elec"], "other_operational_cost", b64(cost, "float"), "base"])
    keep.append(["unit", "peaker", "availability",
                 _stoch_series({"rlz": [1.0, 0.0, 1.0], "high": [1.0, 1.0, 1.0], "low": [1.0, 1.0, 1.0]}), "stoch"])
    data["parameter_values"] = keep


@pytest.mark.solver
def test_t_a2_fix_yields_to_a_realized_outage(tmp_path) -> None:
    from flextool.engine import run_chain_from_db

    data = json.loads(T0_FIXTURE.read_text(encoding="utf-8"))
    _two_peakers(data)
    url = new_db(tmp_path / "t.sqlite", data)
    with capture_coded() as got:
        steps = run_chain_from_db(url, "stoch_t0_commit", work_folder=tmp_path / "work", warm=False,
                                  keep_solutions=True)
    assert list(steps) == [PARENT, SIBLING]
    assert all(s.solution.optimal for s in steps.values())

    def online(step, d: str) -> dict:
        df = utf8(step.solution.value("v_online_integer")).filter(pl.col("d") == d)
        return {p: [round(v, 9) + 0.0 for v in g.sort("t")["value"]] for (p,), g in df.group_by("p")}

    for d in ("p2035_high", "p2035_low"):
        assert online(steps[PARENT], d) == {"peaker": [1.0, 1.0, 1.0], "dear": [1.0, 1.0, 1.0]}, d
    assert online(steps[SIBLING], "p2035") == {"peaker": [1.0, 0.0, 1.0], "dear": [1.0, 1.0, 1.0]}
    pins = utf8(steps[SIBLING].flex_data.p_fix_online.frame)
    assert sorted(pins.select("p", "t", "value").rows()) == [
        ("dear", "t0001", 1.0), ("dear", "t0002", 1.0), ("dear", "t0003", 1.0),
        ("peaker", "t0001", 1.0), ("peaker", "t0002", 0.0), ("peaker", "t0003", 1.0)]
    assert got.names("W-0599") == ["peaker"] and got.names("W-0592") == []


def _six_hours(data: dict) -> None:
    """T-a2p: the T-a2 model over six 1-h steps (module docstring)."""
    ts = [f"t000{i}" for i in range(1, 7)]
    data["entities"].append(["group__unit", ["stoch_g", "dear"], None])
    rows = [r for r in data["parameter_values"] if not (r[1] in ("peaker", "dear") and r[2] == "availability")]
    for r in rows:
        if r[1] == "y3h" and r[2] == "timestep_duration":
            r[3] = b64({"index_type": "str", "data": [[t, 1.0] for t in ts]}, "map")
        elif r[1] == "ts1" and r[2] == "timeset_duration":
            r[3] = b64({"index_type": "str", "data": [["t0001", 6.0]]}, "map")
        elif r[1] == "elec" and r[2] == "inflow":
            r[3] = b64({"index_type": "str", "data": [[t, -80.0 if t == "t0001" else -150.0] for t in ts]}, "map")
    for u, rlz in (("peaker", [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]), ("dear", [1.0, 1.0, 1.0, 0.0, 1.0, 1.0])):
        rows += [["unit", u, "min_uptime", b64(4.0, "float"), "base"],
                 ["unit", u, "minimum_time_method", b64("min_uptime", "str"), "base"],
                 ["unit", u, "availability", _stoch_series({"rlz": rlz, "high": [1.0] * 6, "low": [1.0] * 6}),
                  "stoch"]]
    data["parameter_values"] = rows


@pytest.mark.solver
def test_t_a2p_fixes_are_lowered_only_at_the_outage(tmp_path) -> None:
    from flextool.engine import run_chain_from_db

    data = json.loads(T0_FIXTURE.read_text(encoding="utf-8"))
    _two_peakers(data)
    _six_hours(data)
    url = new_db(tmp_path / "t.sqlite", data)
    with capture_coded() as got:
        steps = run_chain_from_db(url, "stoch_t0_commit", work_folder=tmp_path / "work", warm=False,
                                  keep_solutions=True)
    assert list(steps) == [PARENT, SIBLING]
    assert all(s.solution.optimal for s in steps.values())

    def online(step, d: str) -> dict:
        df = utf8(step.solution.value("v_online_integer")).filter(pl.col("d") == d)
        return {p: [round(v, 9) + 0.0 for v in g.sort("t")["value"]] for (p,), g in df.group_by("p")}

    for d in ("p2035_high", "p2035_low"):
        assert online(steps[PARENT], d) == {"peaker": [1.0] * 6, "dear": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, d
    assert online(steps[SIBLING], "p2035") == {"peaker": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                                               "dear": [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]}
    pins = utf8(steps[SIBLING].flex_data.p_fix_online.frame)
    assert sorted(pins.select("p", "t", "value").rows()) == [
        *[("dear", f"t000{i + 1}", v) for i, v in enumerate([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])],
        *[("peaker", f"t000{i + 1}", v) for i, v in enumerate([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])]]
    assert got.names("W-0599") == ["dear", "peaker"] and got.names("W-0592") == []


# ─── T-a1x / T-a1r: indirect (extraction CHP) units ─────────────────────────


@pytest.fixture(scope="module")
def chps(tmp_path_factory):
    unit = dict(min_load=0.5, startup_method="linear", startup_cost=10.0, min_uptime=100.0, minimum_time_method="min_uptime")
    heat = {3: 200.0, 5: 350.0, 9: 500.0, 13: 0.0, 17: 500.0}
    less = {t: 0.6 * mw for t, mw in heat.items()}
    return _rolls(tmp_path_factory, "chps", [
        _system(case, less if case == "low" else heat, unit, outage, chp=True)
        for case, outage in (("none", None), ("low", {13: 0.1}), ("high", {13: 0.3}), ("gap", {13: 0.0, 17: 1.0}))], horizon=4.0, rolls=5)


def _carried(roll, case: str) -> list[float]:
    """The units online that the carried minimum up-time asks of the unit of *case*, step by step."""
    frame = roll.flex_data.uptime_carry
    return [] if frame is None else utf8(frame).filter(pl.col("p") == f"u_{case}").sort("t")["value"].to_list()


@pytest.mark.solver
def test_t_a1x_indirect_unit_limited_by_its_output_sum(chps) -> None:
    rolls, got = chps
    for case, online in (("none", [0.2, 0.35, 0.5]), ("low", [0.12, 0.21, 0.3]), ("high", [0.2, 0.35, 0.5]), ("gap", [0.2, 0.35, 0.5])):
        assert [_series(r, "v_online_linear", case)[-1] for r in rolls[:3]] == pytest.approx(online, abs=1e-6), case
    assert _series(rolls[3], "v_online_linear", "low") == [0.0] * 4 and _carried(rolls[3], "low") == []
    assert max(_series(rolls[4], "v_online_linear", "low")) <= 0.2 + 1e-6
    for case in ("none", "high"):
        for roll in rolls[3:]:
            assert _carried(roll, case) == pytest.approx([0.5] * 4, abs=1e-6), case
            assert _series(roll, "v_online_linear", case) == pytest.approx([0.5] * 4, abs=1e-6), case
    _yields(got, {f"u_{case}": "carried minimum up-time ends at step (p2020, t0013)" for case in ("low", "gap")})


@pytest.mark.solver
def test_t_a1r_cut_uptime_does_not_resume_after_the_outage(chps) -> None:
    """A carried up-time that an outage cut does not come back in the next roll (module docstring)."""
    rolls, _got = chps
    assert _series(rolls[3], "v_online_linear", "gap") == [0.0] * 4
    r4 = rolls[4].flex_data
    rco = utf8(r4.p_roll_continue_online.frame).filter(pl.col("p") == "u_gap")
    assert rco["value"].to_list() == pytest.approx([0.0], abs=1e-9)
    assert _carried(rolls[4], "gap") == []
    # The history still holds the start-ups before the outage (what the uncapped carry was built from).
    hist = r4.online_startup_history.filter(pl.col("p").cast(pl.Utf8) == "u_gap")
    assert hist["startup"].cast(pl.Float64).sum() == pytest.approx(0.5, abs=1e-6)
    for var in ("v_online_linear", "v_startup_linear"):
        assert _series(rolls[4], var, "gap")[0] == pytest.approx(0.5, abs=1e-6), var


@pytest.mark.solver
def test_t_a1r_cap_does_not_bind_without_an_outage(chps) -> None:
    """The unit without an outage: every roll's minimum_uptime row at the carried step held ĉ ≥ the start-ups
    it covered, so the capped carry equals the uncapped one exactly (``mintime_roll_carry`` on the roll's own
    frames): the LP is unchanged."""
    from flextool.engine.preprocess.params._mintime import mintime_roll_carry

    rolls, _got = chps
    for roll in rolls[1:]:
        fd = roll.flex_data
        raw = mintime_roll_carry(fd.dt, fd.p_step_duration, fd.dt_ramp_link, fd.dt_ramp_carry,
                                 fd.online_startup_history, [("u_none", 100.0)], "startup", fd.period_branch_full)
        of_unit = pl.col("p") == "u_none"
        assert raw.filter(of_unit).height == 4 and fd.uptime_carry.filter(of_unit).equals(raw.filter(of_unit))


# ─── T-a1c: a coarse unit is judged on its coarse-step means ────────────────


@pytest.mark.solver
def test_t_a1c_coarse_unit_keeps_its_carry(tmp_path_factory) -> None:
    from flextool.engine import run_chain_from_db
    from tests.engine.test_coarse_flows import LH2

    u = "liquefier_A"
    vals = [["solve", "lh2_week", "solve_mode", b64("rolling_window", "str")],
            ["solve", "lh2_week", "rolling_solve_horizon", b64(72.0, "float")],
            ["solve", "lh2_week", "rolling_solve_jump", b64(36.0, "float")],
            ["unit", u, "startup_method", b64("linear", "str")], ["unit", u, "min_load", b64(0.5, "float")],
            ["unit", u, "min_uptime", b64(96.0, "float")],
            ["unit", u, "minimum_time_method", b64("min_uptime", "str")],
            ["unit", u, "startup_cost", b64(50.0, "float")],
            ["unit", u, "availability", b64({"index_type": "str", "index_name": "time", "data": [
                [f"t{i:04d}", 0.0 if i == 80 else 1.0] for i in range(1, 169)]}, "map")]]
    url, scen = make_db(tmp_path_factory, alt="coarse_outage", values=vals,
                        base_chain=scenario_chain(LH2, "lh2_three_region"),
                        fixture_json=LH2)
    with capture_coded() as got:
        steps = run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("coarse_outage_w"),
                                  keep_solutions=True)
    assert all(s.solution.optimal for s in steps.values())
    roll2 = steps["lh2_week_roll_2"].flex_data
    assert u in set(utf8(roll2.processCoarse)["p"])
    carry = utf8(roll2.uptime_carry).filter(pl.col("p") == u)
    # The carry reaches past the blocked hour to the first fine steps of the next coarse steps, uncut (a per-fine-step
    # B would cut it from t0080 on: the carry at t0097 and t0109 would be gone).
    assert {"t0073", "t0080", "t0097", "t0109"} <= set(carry["t"])
    assert got.names("W-0592") == []


# ─── T-a2r: a level without min limits keeps the pins ───────────────────────


@pytest.mark.solver
def test_t_a2r_min_limits_level_keeps_the_pins(tmp_path) -> None:
    from flextool.engine import run_chain_from_db

    data = json.loads(T0_FIXTURE.read_text(encoding="utf-8"))
    _two_peakers(data)
    for stage in ("stoch_rd_uc", "stoch_rd_dispatch"):
        data["parameter_values"].append(["solve", stage, "reduce_unit_detail_method",
                                         b64("integers_min_limits", "str"), "base"])
    for u in ("peaker", "dear"):
        data["parameter_values"].append(["unit", u, "startup_cost", b64(1.0, "float"), "base"])
    url = new_db(tmp_path / "t.sqlite", data)
    with capture_coded() as got:
        steps = run_chain_from_db(url, "stoch_t0_commit", work_folder=tmp_path / "work", warm=False,
                                  keep_solutions=True)
    assert list(steps) == [PARENT, SIBLING]
    assert all(s.solution.optimal for s in steps.values())
    pins = utf8(steps[SIBLING].flex_data.p_fix_online.frame)
    assert sorted(set(pins["p"])) == ["dear", "peaker"] and pins.height == 6
    df = utf8(steps[SIBLING].solution.value("v_online_integer")).filter(pl.col("p") == "peaker").sort("t")
    assert [round(v, 9) + 0.0 for v in df["value"]] == [1.0, 1.0, 1.0]
    assert got.names("W-0592") == []
