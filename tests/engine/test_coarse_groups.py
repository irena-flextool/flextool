"""Coarse ``new_stepduration`` groups (#11, #12, #33, #36, #8).

A node of a group whose ``new_stepduration`` is longer than the solve's step is balanced once
per coarse step by summing its fine balance terms (``nodeBalanceCoarse_eq``), and a coarse storage node keeps one
state per coarse step (``stateConstantCoarse_eq``).  A unit or connection whose balance nodes are all coarse has
one flow per coarse step (``tests/engine/test_coarse_flows.py``), with online variables
its units online and with reserves its reserve once per coarse step (``tests/engine/test_coarse_online_reserves.py``),
and the nodes of an all-coarse DC network one angle per coarse step (``tests/engine/test_coarse_row_rule.py``); every
other flow, online status, reserve and angle stays on the solve's step; listing a unit or connection in a coarse
group has no effect on time resolution (the default, warned where it would have mattered).

Fixtures: ``tests/fixtures/lh2_three_region.json`` (h2_* / lh2_* in the 24-h ``daily_group``, elec_* hourly),
``tests.json`` (battery in an added 24-h group), ``case14_dc_power_flow.json`` (bus_14 in an added 2-h group),
``stochastics.json``, ``lh2_three_region_rp_invest.json``, each with an override alternative built from JSON under
the pytest tmp dir.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _self_discharge
from flextool.engine.model._pdt_join import compute_nodeState_dt
from tests._support.coded_warnings import capture_coded
from tests.db_utils import b64_map, scenario_chain, storage_rows
from tests.engine._lp_rows import coef, row_bounds, row_terms
from tests.engine._unit_db import (
    FLEXTOOL_ROOT,
    b64,
    build,
    fullyear_first_periods,
    last_stochastic,
    make_db,
    run,
    utf8,
)

pytestmark = pytest.mark.solver

FIX = FLEXTOOL_ROOT / "tests" / "fixtures"
LH2 = FIX / "lh2_three_region.json"
LH2_RP = FIX / "lh2_three_region_rp_invest.json"
DC = FIX / "case14_dc_power_flow.json"
STOCH = FIX / "stochastics.json"
BATTERY = ["init", "west", "wind", "coal", "battery"]
DAILY = [["group", "daily", None], ["group__node", ["daily", "battery"], None]]


def _run(tmp_path_factory, alt, values, chain, entities=None, fixture_json=None) -> dict:
    kw = {} if fixture_json is None else {"fixture_json": fixture_json}
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=list(chain), entities=entities, **kw)
    return run(tmp_path_factory, url, scen)


def _run_wf(tmp_path_factory, alt, values, chain, entities=None, fixture_json=None) -> tuple[dict, Path]:
    """As ``_run``, also returning the work folder (outputs under ``output_raw/``)."""
    from flextool.engine import run_chain_from_db

    kw = {} if fixture_json is None else {"fixture_json": fixture_json}
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=list(chain), entities=entities, **kw)
    wf = tmp_path_factory.mktemp(f"{alt}_w")
    return run_chain_from_db(url, scen, work_folder=wf, keep_solutions=True), wf


def _last(steps: dict):
    """The last solve, not an engine-added realization solve after a stochastic one."""
    return last_stochastic(steps)


def _steps_of(fd, node: str, period: str | None = None) -> dict[str, list[str]]:
    """coarse step b_first -> its fine steps, in order, of ``node`` (in ``period`` when given)."""
    ncs = utf8(fd.node_coarse_step).filter(pl.col("n") == node)
    if period is not None:
        ncs = ncs.filter(pl.col("d") == period)
    out: dict[str, list[str]] = {}
    for _n, _d, b, t in ncs.iter_rows():
        out.setdefault(b, []).append(t)
    return out


# ---------------------------------------------------------------------------
# lh2: arcs between hourly and daily nodes conserve energy (#11), own arcs only (#8), explicit units (#36)


#: Next to the units of the fixture: elz_u (elec_A hourly -> h2_A daily, efficiency 0.7), listed in daily_group itself, and
#: liq_two, a liquefier with two outputs (h2_A -> lh2_A and lh2_B, all daily).
LH2_ENTITIES = [["unit", "elz_u", None], ["unit__inputNode", ["elz_u", "elec_A"], None],
                ["unit__outputNode", ["elz_u", "h2_A"], None], ["group__unit", ["daily_group", "elz_u"], None],
                ["unit", "liq_two", None], ["unit__inputNode", ["liq_two", "h2_A"], None],
                *(["unit__outputNode", ["liq_two", n], None] for n in ("lh2_A", "lh2_B"))]
LH2_VALUES = [*(["unit", u, param, value] for u, eta, mw in (("elz_u", 0.7, 300.0), ("liq_two", 0.8, 60.0))
                for param, value in (("efficiency", b64(eta)), ("existing", b64(mw)),
                                     ("conversion_method", b64("constant_efficiency")))),
              *(["unit__outputNode", ["liq_two", n], "max_share_of_capacity", b64(0.5)] for n in ("lh2_A", "lh2_B"))]


@pytest.fixture(scope="module")
def lh2(tmp_path_factory):
    """``(step, LP, work folder, warnings)`` of the lh2 model with :data:`LH2_ENTITIES`."""
    from flextool.engine.preprocess.params import _coarse

    with pytest.MonkeyPatch.context() as patch, capture_coded() as got:
        patch.setattr(_coarse, "_WARNED", set())        # the warning is given once per run
        steps, wf = _run_wf(tmp_path_factory, "c_lh2", LH2_VALUES, scenario_chain(LH2, "lh2_three_region"), LH2_ENTITIES, LH2)
    step = _last(steps)
    return step, build(step.flex_data), wf, got


def test_mixed_arc_conserves_energy(lh2) -> None:
    """electrolyser_A (elec_A hourly -> h2_A daily, efficiency 0.7): every hour's forward flow is in h2_A's daily
    row with +unitsize·Δt and in elec_A's hourly row with −unitsize/0.7·Δt.  Before (#11 b): the daily row held
    only t0001 with the 24-h weight (−6000) and the other 23 hours created hydrogen from free electricity."""
    _, pb, _, _ = lh2
    coarse = row_terms(pb, "nodeBalanceCoarse_eq", "h2_A,y2030,")
    fine = row_terms(pb, "nodeBalance_eq", "elec_A,y2030,")
    assert "nodeBalanceCoarse_eq[h2_A,y2030,t0001]" in coarse and not row_terms(pb, "nodeBalance_eq", "h2_A,")
    day = coarse["nodeBalanceCoarse_eq[h2_A,y2030,t0001]"]
    for h in range(1, 25):
        col = f"v_flow[electrolyser_A,elec_A,h2_A,y2030,t{h:04d}]"
        assert day[col] == pytest.approx(250.0)
        assert fine[f"nodeBalance_eq[elec_A,y2030,t{h:04d}]"][col] == pytest.approx(-250.0 / 0.7)
    assert not any("t0025" in c for c in day if c.startswith("v_flow"))


def test_both_coarse_arc_one_column_per_step(lh2) -> None:
    """liquefier_A (h2_A daily -> lh2_A daily, efficiency 0.85) and pipe_AB (lh2_A <-> lh2_B daily): a process
    between coarse nodes has one flow column per day (the coarse step's first hour), in both nodes' daily rows
    with the day's 24 h: +24·unitsize at the sink, −24·unitsize/0.85 at the liquefier's source.  The other 23
    hours have no column, so no cost or output can read a free one (#11 a: they were free columns that costs and
    outputs still read)."""
    step, pb, _, _ = lh2
    us = float(utf8(step.flex_data.p_unitsize.frame).filter(pl.col("p") == "liquefier_A")["value"][0])
    h2 = row_terms(pb, "nodeBalanceCoarse_eq", "h2_A,y2030,t0025")["nodeBalanceCoarse_eq[h2_A,y2030,t0025]"]
    lh2_a = row_terms(pb, "nodeBalanceCoarse_eq", "lh2_A,y2030,t0025")["nodeBalanceCoarse_eq[lh2_A,y2030,t0025]"]
    liq = "v_flow[liquefier_A,h2_A,lh2_A,y2030,t0025]"
    assert lh2_a[liq] == pytest.approx(24.0 * us) and h2[liq] == pytest.approx(-24.0 * us / 0.85)
    assert "v_flow[pipe_AB,lh2_A,lh2_B,y2030,t0025]" in lh2_a and "v_flow[pipe_AB,lh2_B,lh2_A,y2030,t0025]" in lh2_a
    cols = pb.canonicalise().col_names
    for h in range(26, 49):
        assert f"v_flow[liquefier_A,h2_A,lh2_A,y2030,t{h:04d}]" not in cols
        assert f"v_flow[pipe_AB,lh2_A,lh2_B,y2030,t{h:04d}]" not in cols


def test_block_row_own_arcs(lh2) -> None:
    """liq_two with the outputs lh2_A and lh2_B (#8): lh2_A's daily row holds only arcs into or out of lh2_A, lh2_B's
    only those of lh2_B.  Before: each row held the output arcs of both nodes."""
    _, pb, _, _ = lh2
    for node, other in (("lh2_A", "lh2_B"), ("lh2_B", "lh2_A")):
        row = row_terms(pb, "nodeBalanceCoarse_eq", f"{node},y2030,t0001")[f"nodeBalanceCoarse_eq[{node},y2030,t0001]"]
        liq = [c for c in row if c.startswith("v_flow[liq_two,")]
        assert liq and all(f",{node},y2030," in c for c in liq)
        assert not any(f"liq_two,{other}," in c or f",{other},y2030" in c for c in liq)


def test_explicit_coarse_unit_fine_side(lh2) -> None:
    """elz_u (elec_A hourly -> h2_A daily) listed in daily_group (#36): its flow enters elec_A's hourly balance at
    every hour and h2_A's daily balance; a warning says the listing has no effect on time resolution.  Before:
    no elec_A term at all (block-compatibility filter) — hydrogen from free electricity."""
    _, pb, _, got = lh2
    fine = row_terms(pb, "nodeBalance_eq", "elec_A,y2030,")
    for h in range(1, 169):
        row = fine[f"nodeBalance_eq[elec_A,y2030,t{h:04d}]"]
        assert coef(row, f"v_flow[elz_u,elec_A,h2_A,y2030,t{h:04d}]") < 0
    day = row_terms(pb, "nodeBalanceCoarse_eq", "h2_A,y2030,t0001")["nodeBalanceCoarse_eq[h2_A,y2030,t0001]"]
    assert sum(1 for c in day if c.startswith("v_flow[elz_u,")) == 24
    assert got.names("W-0507") == ["elz_u, daily_group"]
    assert "elec_A" in got.detail("W-0507", "elz_u, daily_group")
    assert len(got.lines("W-0507")) == 1


def test_coarse_outputs_expanded(lh2) -> None:
    """The written v_flow of liquefier_A and pipe_AB (one flow per day) holds the day's LP value at every hour, so
    the hourly output energy Σ flow·Δt equals the LP's daily energy; the coarse storage state is constant within
    each day.  Before (one flow per hour) the output was the LP's hourly values."""
    step, _, wf, _ = lh2
    out = pl.read_parquet(next((wf / "output_raw").glob("v_flow__*.parquet")))
    flows = utf8(step.solution.value("v_flow"))
    for p, src, snk in (("liquefier_A", "h2_A", "lh2_A"), ("pipe_AB", "lh2_A", "lh2_B")):
        lp = flows.filter((pl.col("p") == p) & (pl.col("source") == src) & (pl.col("sink") == snk)).sort("t")
        assert lp.height == 7
        col = next(c for c in out.columns if p in c and src in c and snk in c)
        assert out.height == 168
        assert out[col].to_list() == pytest.approx([v for v in lp["value"].to_list() for _ in range(24)], abs=1e-9)
        assert sum(out[col].to_list()) == pytest.approx(24.0 * sum(lp["value"].to_list()), abs=1e-6)
    state = utf8(step.solution.value("v_state")).filter(pl.col("n") == "lh2_A").sort("t")["value"].to_list()
    for day in range(7):
        assert max(state[24 * day:24 * day + 24]) - min(state[24 * day:24 * day + 24]) < 1e-7


def test_rp_coarse_rows_start_from_rp_state(tmp_path_factory) -> None:
    """lh2 representative periods (bind_within_period_blended_weights, daily lh2 nodes): each representative
    day's first coarse row carries the free start state v_state_rp_start, and the coarse steps restart at each
    representative block."""
    step = _last(_run(tmp_path_factory, "c_rp", [], scenario_chain(LH2_RP, "lh2_three_region_rp_invest"),
                      fixture_json=LH2_RP))
    fd = step.flex_data
    assert sorted(_steps_of(fd, "lh2_A", "y2030")) == ["t0001", "t0025"]
    assert sorted(_steps_of(fd, "lh2_A", "y2040")) == ["t0049", "t0073"]
    pb = build(fd)
    rows = row_terms(pb, "nodeBalanceCoarse_eq", "lh2_A,y2030,")
    for b in ("t0001", "t0025"):
        assert f"v_state_rp_start[lh2_A,y2030,{b}]" in rows[f"nodeBalanceCoarse_eq[lh2_A,y2030,{b}]"]


# ---------------------------------------------------------------------------
# DC power flow bus on a coarse group (#33)


def test_dc_coarse_bus_back_flow(tmp_path_factory) -> None:
    """case14 bus_14 (storage) in a 2-h group: its first coarse row holds v_flow and v_flow_back of both its
    lines at t0001 and t0002 (±unitsize·Δt).  Before (#33): only the two forward t0001 terms, no v_flow_back, so
    bus_14 exported at capacity without its balance seeing it."""
    s_ents, s_vals = storage_rows("bus_14", unit_size_energy=100.0, number_of_existing_storages=1.0, storage_state_start=0.5,
                                  storage_start_end_method="fix_start", pack=b64, described=True)
    ents = [["timeline", "tl_dispatch", None], ["group", "blk", None], ["group__node", ["blk", "bus_14"], None], *s_ents]
    vals = [["timeline", "tl_dispatch", "timestep_duration", b64_map({f"t000{i}": 1.0 for i in range(1, 5)}, "time")],
            ["timeset", "ts_dispatch", "timeset_duration", b64_map({"t0001": 4.0}, "time")],
            ["group", "blk", "new_stepduration", b64(2.0)], *s_vals]
    step = _last(_run(tmp_path_factory, "c_dcs", vals, scenario_chain(DC, "dc_opf_test"), ents, DC))
    row = row_terms(build(step.flex_data), "nodeBalanceCoarse_eq", "bus_14,")
    terms = row[next(k for k in row if k.endswith(",t0001]"))]
    for line in ("line_13_14", "line_9_14"):
        for t in ("t0001", "t0002"):
            fwd = terms[next(c for c in terms if c.startswith(f"v_flow[{line},") and c.endswith(f",{t}]"))]
            back = terms[next(c for c in terms if c.startswith(f"v_flow_back[{line},") and c.endswith(f",{t}]"))]
            assert fwd == pytest.approx(-back) and fwd != 0


# ---------------------------------------------------------------------------
# tests.json battery: coarse relative to the solve's step, rolling, binding methods, two groups


def test_groups_of_a_two_hour_solve(tmp_path_factory) -> None:
    """The solve's new_stepduration is 2; battery stands in a 24-h group, ev_battery in a 48-h group, west in a group of
    the solve's own 2 h.  Coarse is relative to the solve's step, so only the two storages are: battery with the steps
    t0001 and t0025 of 12 two-hour steps each, ev_battery with one of 24, no row with states of both; west keeps one
    balance per 2 h, 24 in the two days.  Before: every node of the 2-h solve counted as coarse (absolute 1-h
    threshold), and all groups shared one period_block_time, so each node got the other's rows."""
    step = _last(_run(tmp_path_factory, "c_2h", [["group", "daily", "new_stepduration", b64(24.0)],
                                                 ["group", "twoday", "new_stepduration", b64(48.0)],
                                                 ["group", "own_step", "new_stepduration", b64(2.0)],
                                                 ["solve", "y2020_2day_dispatch", "new_stepduration", b64(2.0)]],
                      BATTERY + ["ev"], DAILY + [
                          ["group", "twoday", None], ["group__node", ["twoday", "ev_battery"], None],
                          ["group", "own_step", None], ["group__node", ["own_step", "west"], None]]))
    fd = step.flex_data
    assert sorted(utf8(fd.nodeCoarse)["n"].to_list()) == ["battery", "ev_battery"]
    assert {b: len(ts) for b, ts in _steps_of(fd, "battery").items()} == {"t0001": 12, "t0025": 12}
    assert {b: len(ts) for b, ts in _steps_of(fd, "ev_battery").items()} == {"t0001": 24}
    pb = build(fd)
    rows = row_terms(pb, "nodeBalanceCoarse_eq")
    assert sorted(rows) == ["nodeBalanceCoarse_eq[battery,p2020,t0001]", "nodeBalanceCoarse_eq[battery,p2020,t0025]",
                            "nodeBalanceCoarse_eq[ev_battery,p2020,t0001]"]
    for name, terms in rows.items():
        node = name.split("[")[1].split(",")[0]
        assert all(f"[{node}," in c for c in terms if c.startswith(("v_state[", "vq_state_")))
    assert sorted(row_terms(pb, "nodeBalance_eq", "west,")) == [
        f"nodeBalance_eq[west,p2020,t{h:04d}]" for h in range(1, 49, 2)]


def test_group_step_not_multiple_raises(tmp_path_factory) -> None:
    """A coarse group step that is not a multiple of the solve's step (5 h on a 2-h solve) is a configuration
    error.  Before: NotImplementedError inside the block emitter, swallowed by run_model — the coarse handling
    silently disappeared."""
    with pytest.raises(FlexToolConfigError, match="not a multiple"):
        _run(tmp_path_factory, "c_5h", [["group", "daily", "new_stepduration", b64(5.0)],
                                        ["solve", "y2020_2day_dispatch", "new_stepduration", b64(2.0)]],
             BATTERY, DAILY)


def _rolling(jump: float) -> list:
    return [["group", "daily", "new_stepduration", b64(24.0)],
            ["solve", "dispatch_fullYear_roll", "period_timeset", b64_map({"p2020": "fullYear"})],
            ["solve", "dispatch_fullYear_roll", "realized_periods", b64(["p2020"])],
            ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", b64(48.0)],
            ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", b64(jump)]]


def _alpha_beta_of_step(fd, node: str, d: str, b_first: str) -> tuple[float, float]:
    """(α_b, β_b) of the self-discharge of a coarse step: α summed over its fine steps, β at its first step."""
    frame = _self_discharge.loss_coefficients(fd, compute_nodeState_dt(fd)).frame.with_columns(
        pl.col(c).cast(pl.Utf8) for c in ("n", "d", "t"))
    steps = utf8(fd.node_coarse_step).filter((pl.col("n") == node) & (pl.col("d") == d) & (pl.col("b_first") == b_first))
    rows = frame.join(steps.select("n", "d", "t"), on=["n", "d", "t"], how="inner")
    return float(rows["alpha"].sum()), float(rows.filter(pl.col("t") == b_first)["beta"][0])


def test_coarse_rolling(tmp_path_factory) -> None:
    """battery (bind_forward_only) in a 24-h group, rolling 48 h / 24 h over 72 h: every roll has coarse rows, and
    the first coarse row of rolls 2 and 3 hands over the previous roll's state (its bound carries
    roll_continue_state).  Before: rolls never built the coarse frames (the battery was balanced hourly).  A cyclic
    battery takes no carry (#119, tests/engine/test_rolling_storage_scopes.py)."""
    steps = list(_run(tmp_path_factory, "c_roll", _rolling(24.0),
                      BATTERY + ["bind_battery_forward", "fullYear", "dispatch_fullYear_roll"], DAILY).values())
    assert len(steps) == 3
    for i, step in enumerate(steps):
        fd = step.flex_data
        pb = build(fd)
        rows = row_bounds(pb, "nodeBalanceCoarse_eq", "battery,")
        assert rows, f"roll {i + 1}: no coarse rows"
        if i == 0:
            continue
        first = utf8(fd.dt)["t"][0]
        su = float(fd.p_state_unitsize.frame["value"][0])
        carried = float(utf8(fd.p_roll_continue_state.frame).filter(pl.col("n") == "battery")["value"][0])
        inflow = (utf8(fd.p_inflow.frame).filter(pl.col("n") == "battery")
                  .join(utf8(fd.node_coarse_step).filter(pl.col("b_first") == first), on=["n", "d", "t"]))
        lo, _hi = rows[f"nodeBalanceCoarse_eq[battery,p2020,{first}]"]
        # The carry is the coarse step's previous state: weighted by (1 − β_b) of its self-discharge.
        _alpha, beta = _alpha_beta_of_step(fd, "battery", "p2020", first)
        assert lo == pytest.approx(-float(inflow["value"].sum()) - (1 - beta) * carried)
        terms = row_terms(pb, "nodeBalanceCoarse_eq", f"battery,p2020,{first}")[
            f"nodeBalanceCoarse_eq[battery,p2020,{first}]"]
        # The state terms telescope to −state_unitsize (end of the coarse step; the start is the carry in the
        # bound) plus the self-discharge, and there is no wrap: only states of the coarse step itself.
        states = {c: v for c, v in terms.items() if c.startswith("v_state[")}
        assert sum(states.values()) < -su * 0.99
        in_step = set(utf8(fd.node_coarse_step).filter((pl.col("n") == "battery") & (pl.col("b_first") == first))["t"])
        assert {c.rstrip("]").split(",")[-1] for c in states} <= in_step
        prev = steps[i - 1]
        last_realized = utf8(prev.flex_data.realized_dispatch)["step"][-1]
        state = utf8(prev.solution.value("v_state")).filter((pl.col("n") == "battery")
                                                             & (pl.col("t") == last_realized))["value"][0]
        assert carried == pytest.approx(state * su, rel=1e-9, abs=1e-9)


def test_coarse_steps_restart_at_a_jump_that_is_not_a_whole_coarse_step(tmp_path_factory) -> None:
    """Rolling 36 h / 18 h over the 72-h year with a 24-h group (a jump that is not a multiple of the group step) and
    coal_plant committed with min_uptime / min_downtime 5 h (its units online are carried from roll to roll; its up-time is
    not, as a coarse step of 18 h is longer than the 5 h): every roll solves, and each roll's coarse steps start at the roll's first step and end at its realized end, so no
    coarse step spans a roll boundary.  Hand-derived: rolls start at t0001, t0019, t0037, t0055; roll k's realized
    hours form one 18-h coarse step and its look-ahead another (a run ends after the last realized step; 18 h < 24 h
    closes no chunk earlier); the last roll holds t0055-t0072 only.  West is in the group too, so coal_plant (whose
    balance node is then coarse) is a coarse process: its units online are one per coarse step and the carry meets a
    coarse balance row at each roll's first step, the case that once made a later roll infeasible."""
    values = [v if v[2] != "rolling_solve_horizon" else [*v[:3], b64(36.0)] for v in _rolling(18.0)]
    chain = BATTERY + ["coal_min_load", "coal_min_updowntime", "bind_battery_forward", "fullYear",
                       "dispatch_fullYear_roll"]
    steps = list(_run(tmp_path_factory, "c_roll18", values, chain,
                      DAILY + [["group__node", ["daily", "west"], None]]).values())
    assert len(steps) == 4
    starts = ["t0001", "t0019", "t0037", "t0055"]
    for k, step in enumerate(steps):
        want = {starts[k]: 18} if k == 3 else {starts[k]: 18, starts[k + 1]: 18}
        for node in ("battery", "west"):
            assert {b: len(ts) for b, ts in _steps_of(step.flex_data, node).items()} == want, (k, node)
        if k == 0:
            continue
        # The carry reaches every later roll: the battery level and coal_plant's units online realized by the
        # previous roll (the units online the coarse row of the roll's first step continues from).
        fd = step.flex_data
        assert "battery" in utf8(fd.p_roll_continue_state.frame)["n"].to_list(), k
        assert "coal_plant" in utf8(fd.p_roll_continue_online.frame)["p"].to_list(), k


def test_coarse_rolling_cut_at_realized_end(tmp_path_factory) -> None:
    """Rolling 48 h / 12 h with a 24-h group: each roll's coarse steps end at its last realized step (t0012 in roll 1:
    t0001-12, t0013-36, t0037-48), so the state a roll hands over is the state after the realized hours only, never one
    that already includes look-ahead flows.  ``model.output_horizon`` (write the whole horizon) changes nothing in it;
    once the cut read the output rows, so roll 1 got the coarse steps t0001-24 / t0025-48."""
    steps = list(_run(tmp_path_factory, "c_roll12", _rolling(12.0) + [["model", "flexTool", "output_horizon", b64("yes")]],
                      BATTERY + ["fullYear", "dispatch_fullYear_roll"], DAILY).values())
    assert len(steps) == 6
    first = _steps_of(steps[0].flex_data, "battery")
    assert {b: len(ts) for b, ts in first.items()} == {"t0001": 12, "t0013": 24, "t0037": 12}
    second = _steps_of(steps[1].flex_data, "battery")
    assert {b: len(ts) for b, ts in second.items()} == {"t0013": 12, "t0025": 24, "t0049": 12}
    # The state handed over is the state after the realized hours only: roll 1's state at t0012 (end of its first,
    # 12-h coarse step) equals the start state plus the net energy of t0001-t0012.
    fd, sol = steps[0].flex_data, steps[0].solution
    su = float(utf8(fd.p_state_unitsize.frame).filter(pl.col("n") == "battery")["value"][0])
    state = utf8(sol.value("v_state")).filter(pl.col("n") == "battery").sort("t")
    carried = float(utf8(steps[1].flex_data.p_roll_continue_state.frame).filter(pl.col("n") == "battery")["value"][0])
    assert carried == pytest.approx(float(state.filter(pl.col("t") == "t0012")["value"][0]) * su, rel=1e-9)
    assert state.filter(pl.col("t") <= "t0012")["value"].n_unique() == 1


def test_coarse_storage_binding(tmp_path_factory) -> None:
    """battery bind_forward_only with fix_start in a 24-h group over two periods (ta t0001-24, tb t0025-48): the
    first coarse row carries the start state (no wrap from the last step), and p2025's first coarse row starts
    from p2020's last state.  Before: the block chain was cyclic within each period whatever the binding method,
    and fix_start never reached a coarse node."""
    vals = [["timeset", "ta", "timeline", b64("y2020")], ["timeset", "tb", "timeline", b64("y2020")],
            ["timeset", "ta", "timeset_duration", b64_map({"t0001": 24.0}, "time")],
            ["timeset", "tb", "timeset_duration", b64_map({"t0025": 24.0}, "time")],
            ["solve", "y2020_2day_dispatch", "period_timeset", b64_map({"p2020": "ta", "p2025": "tb"})],
            ["solve", "y2020_2day_dispatch", "realized_periods", b64(["p2020", "p2025"])],
            ["group", "daily", "new_stepduration", b64(24.0)]]
    step = _last(_run(tmp_path_factory, "c_fwd", vals, BATTERY + ["bind_battery_forward"],
                      DAILY + [["timeset", "ta", None], ["timeset", "tb", None]]))
    pb = build(step.flex_data)
    rows = row_terms(pb, "nodeBalanceCoarse_eq", "battery,")
    fd = step.flex_data
    su = float(utf8(fd.p_state_unitsize.frame).filter(pl.col("n") == "battery")["value"][0])
    first = rows["nodeBalanceCoarse_eq[battery,p2020,t0001]"]
    states = {c: v for c, v in first.items() if c.startswith("v_state[")}
    # No wrap: only p2020 states; telescoped they leave −state_unitsize on the day (start − end of the day), plus
    # the self-discharge α_b of the day on its state (the start is the fix_start energy in the bound).
    assert all(c.startswith("v_state[battery,p2020,") for c in states)
    alpha, beta = _alpha_beta_of_step(fd, "battery", "p2020", "t0001")
    # Closed form (oracle batch B, #152): the battery loses 1e-4 per hour, so the 24-h coarse step has
    # h_b = 24·ln(1.0001) = 0.00239988, α_b = h_b/(1 − e^{−h_b}) − 1 = 0.00120042, β_b = 1 − h_b/(e^{h_b} − 1)
    # = 0.00119946 (α_b + β_b = h_b).
    h_b = 24 * math.log1p(1e-4)
    assert beta == pytest.approx(1 - h_b / math.expm1(h_b), rel=1e-9)
    assert beta == pytest.approx(0.00119946, rel=1e-6)
    assert alpha == pytest.approx(h_b / -math.expm1(-h_b) - 1, rel=1e-9)
    assert alpha == pytest.approx(0.00120042, rel=1e-6)
    assert sum(states.values()) == pytest.approx(-su * (1 + alpha), rel=1e-9)
    # fix_start: the start energy state_start × existing is in the bound (the summed −inflow minus it).
    lo, hi = row_bounds(pb, "nodeBalanceCoarse_eq", "battery,p2020,t0001")["nodeBalanceCoarse_eq[battery,p2020,t0001]"]
    inflow = (float(utf8(fd.p_inflow.frame).filter((pl.col("n") == "battery") & (pl.col("d") == "p2020"))
                    ["value"].sum()) if fd.p_inflow is not None else 0.0)
    start = float(utf8((fd.p_state_start * fd.p_state_existing_capacity).frame)
                  .filter((pl.col("n") == "battery") & (pl.col("d") == "p2020"))["value"][0])
    assert start > 0
    assert lo == pytest.approx(-inflow - (1 - beta) * start, rel=1e-9) and hi == pytest.approx(lo)
    # p2025 starts from p2020's last state (forward chain), +state_unitsize·(1 − β_b).
    second = rows["nodeBalanceCoarse_eq[battery,p2025,t0025]"]
    _a2, beta2 = _alpha_beta_of_step(fd, "battery", "p2025", "t0025")
    assert second["v_state[battery,p2020,t0024]"] == pytest.approx(su * (1 - beta2))


def test_coarse_stochastic(tmp_path_factory) -> None:
    """stochastics.json 2-day dispatch with hydro_reservoir in a 24-h group: coarse rows in every period of dt
    (realized and forecast branches); each branch's first coarse row starts from the trunk's state; the
    non-anticipativity rows are those of the hourly model."""
    chain = scenario_chain(STOCH, "2_day_stochastic_dispatch")
    grp = [["group", "daily", None], ["group__node", ["daily", "hydro_reservoir"], None]]
    coarse = _last(_run(tmp_path_factory, "c_sto", [["group", "daily", "new_stepduration", b64(24.0)]], chain, grp,
                        STOCH))
    fine = _last(_run(tmp_path_factory, "c_sto0", [], chain, None, STOCH))
    fd = coarse.flex_data
    periods = set(utf8(fd.dt)["d"].to_list())
    assert set(utf8(fd.node_coarse_step)["d"].to_list()) == periods and len(periods) > 1
    pb, pf = build(fd), build(fine.flex_data)
    rows = row_terms(pb, "nodeBalanceCoarse_eq", "hydro_reservoir,")
    lag = {(d, t): (dp, tp) for d, t, dp, tp in
           utf8(fd.dtttdt).select("d", "t", "d_previous", "t_previous_within_solve").iter_rows()}
    for d in periods - {utf8(fd.dt)["d"][0]}:
        b = min(t for dd, t in utf8(fd.dt).iter_rows() if dd == d)
        dp, tp = lag[(d, b)]
        if dp != d:
            assert f"v_state[hydro_reservoir,{dp},{tp}]" in rows[f"nodeBalanceCoarse_eq[hydro_reservoir,{d},{b}]"]
    na = lambda p: sorted(n for n in p.canonicalise().row_names if n.startswith("non_anticipativity"))  # noqa: E731
    assert na(pb) == na(pf)


# ---------------------------------------------------------------------------
# prices: coarse node prices have the sign of nodeBalance_eq prices; intraperiod blocks too


def test_coarse_price_sign(tmp_path_factory) -> None:
    """west hourly with coal at a constant marginal cost (capacity never binding); node h2 in a 24-h group served
    only by an electrolyser (efficiency 0.7): the h2 price is the west price / 0.7 at every step — the same sign
    as the west price.  Before: the coarse row's dual was extracted with the sign convention of nodeBalance_eq
    although the row was written negated (and hydrogen was free).

    No storage node is in the model: h2 is balanced once a day all the same (before, a coarse group then did nothing), its
    demand the sum of the day's hours, 12·8 + 12·12 = 240 MWh and 3 more on the second day, and west every hour."""
    ents = [["node", "h2", None], ["unit", "elz", None], ["unit__inputNode", ["elz", "west"], None],
            ["unit__outputNode", ["elz", "h2"], None], ["group", "daily", None], ["group__node", ["daily", "h2"], None]]
    demand = b64_map({f"t{h + 1:04d}": -(8.0 if h % 24 < 12 else 12.0) - (3.0 if h == 47 else 0.0) for h in range(48)}, "time")
    vals = [["node", "h2", "node_type", b64("balance")], ["node", "h2", "inflow", demand],
            ["node", "h2", "penalty_up", b64(10000.0)], ["node", "h2", "penalty_down", b64(10000.0)],
            ["unit", "elz", "efficiency", b64(0.7)], ["unit", "elz", "existing", b64(100.0)],
            ["unit", "elz", "conversion_method", b64("constant_efficiency")],
            ["unit", "coal_plant", "existing", b64(5000.0)],
            ["group", "daily", "new_stepduration", b64(24.0)]]
    steps, wf = _run_wf(tmp_path_factory, "c_price", vals, ["init", "west", "coal"], ents)
    fd = _last(steps).flex_data
    pb = build(fd)
    assert row_bounds(pb, "nodeBalanceCoarse_eq") == {
        f"nodeBalanceCoarse_eq[h2,p2020,{b}]": pytest.approx((mwh, mwh)) for b, mwh in (("t0001", 240.0), ("t0025", 243.0))}
    assert not row_terms(pb, "nodeBalance_eq", "h2,") and len(row_terms(pb, "nodeBalance_eq", "west,")) == 48
    dual = pl.read_parquet(next((wf / "output_raw").glob("v_dual_node_balance__*.parquet")))
    west, h2 = dual["west"].to_list(), dual["h2"].to_list()
    assert len(h2) == 48 and len(set(round(w, 6) for w in west)) == 1 and west[0] != 0
    for w, h in zip(west, h2):
        assert h == pytest.approx(w / 0.7, rel=1e-6)


def test_intraperiod_price_sign(tmp_path_factory) -> None:
    """battery bind_intraperiod_blocks on 5weeks: its block price has the sign of the price of the electricity
    node it trades with.  The block row has the sign of nodeBalance_eq (σ = +1).  Before:
    nodeBalanceBlock_eq was written as the negation of nodeBalance_eq but extracted with the nodeBalance_eq sign,
    so the block prices had the opposite sign."""
    _steps, wf = _run_wf(tmp_path_factory, "c_ipb", [], ["init", "west", "wind", "coal", "battery", "5weeks",
                                                         "bind_battery_intraperiod_blocks"])
    dual = pl.read_parquet(next((wf / "output_raw").glob("v_dual_node_balance__*.parquet")))
    bat, west = dual["battery"].to_list(), dual["west"].to_list()
    assert any(abs(b) > 1e-6 for b in bat)
    for b, w in zip(bat, west):
        assert b * w >= -1e-9


# ---------------------------------------------------------------------------
# nested: what the storage solve hands to the rolls of the dispatch, three storages side by side

#: name: (MWh, MW of its connection to west, storage_nested_method); store_12h stands in a 12-h group.
NESTED_STORES = {"store_12h": (200.0, 20.0, "fix_price"), "store_price": (220.0, 23.0, "fix_price"),
                 "store_level": (240.0, 26.0, "fix_quantity")}


@pytest.fixture(scope="module")
def nested(tmp_path_factory) -> dict:
    """Nested invest (24 h) -> storage (6 h) -> dispatch in rolls of 36 h with a jump of 24 h, over p2020 and p2025 of 72 h
    each: rolls 0 and 1 lie in p2020, roll 2 holds p2020 t0049 - p2025 t0012, rolls 3 to 5 start at t0001, t0025 and t0049
    of p2025.  The storages of :data:`NESTED_STORES` have a node and a connection to west of their own."""
    ents = [["group", "half_day", None], ["group__node", ["half_day", "store_12h"], None]]
    vals = [["group", "half_day", "new_stepduration", b64(12.0)], *fullyear_first_periods(2),
            ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", b64(36.0)],
            ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", b64(24.0)]]
    for name, (mwh, mw, method) in NESTED_STORES.items():
        s_ents, s_vals = storage_rows(name, unit_size_energy=1.0, number_of_existing_storages=mwh, storage_state_start=0.25,
                                      storage_start_end_method="fix_start", storage_binding_method="bind_forward_only",
                                      self_discharge_loss=1e-4, storage_nested_method=method, pack=b64, described=True)
        ents += [["node", name, None], *s_ents, ["connection", f"{name}_tie", None],
                 ["connection__node__node", [f"{name}_tie", "west", name], None]]
        vals += [*s_vals, ["node", name, "node_type", b64("balance")], ["node", name, "penalty_up", b64(3000.0)],
                 ["node", name, "penalty_down", b64(3000.0)], ["connection", f"{name}_tie", "existing", b64(mw)],
                 ["connection", f"{name}_tie", "efficiency", b64(0.9)]]
    return _run(tmp_path_factory, "c_nested", vals, scenario_chain(
        FIX / "tests.json", "multi_fullYear_battery_nested_24h_invest_one_solve"), ents)


def _handed(nested: dict, table: str, node: str) -> dict[tuple[str, str], float]:
    """``{(period, step): value}`` of ``node`` in a storage table that the storage solve hands on."""
    frame = getattr(nested["storage_fullYear_6h"].handoff, table)
    return {(d, t): float(v) for n, d, t, v in utf8(frame).select("node", "period", "step", f"p_{table}").iter_rows() if n == node}


def _roll(nested: dict, k: int):
    return nested[f"dispatch_fullYear_roll_roll_{k}"].flex_data


def _parent_step(fd, d: str, t: str) -> str:
    """The step of the storage solve that holds ``(d, t)`` of a roll."""
    (upper,) = utf8(fd.dtt_timeline_matching).filter((pl.col("d") == d) & (pl.col("t") == t))["t_upper"]
    return upper


def _step_weight(fd):
    """``(d, t) -> tw[d,t] · inflation[d] / period share[d] · bw[d,t]``, tw and bw 1 where the solve has none."""
    def per_step(param) -> dict[tuple[str, str], float]:
        if param is None:
            return {}
        return {(d, t): w for d, t, w in utf8(getattr(param, "frame", param)).select("d", "t", "value").iter_rows()}

    tw, bw = per_step(getattr(fd, "p_timestep_weight", None)), per_step(getattr(fd, "pdt_branch_weight", None))
    infl = dict(utf8(fd.p_inflation_op.frame).select("d", "value").iter_rows())
    share = dict(utf8(fd.p_period_share.frame).select("d", "value").iter_rows())
    return lambda d, t: tw.get((d, t), 1.0) * infl[d] / share[d] * bw.get((d, t), 1.0)


def test_nested_fix_price_from_coarse_parent(nested) -> None:
    """store_12h is not coarse in the 24-h solve, and coarse in the 6-h one: the storage solve hands the dispatch the
    price of each fix step = its coarse row's dual / s / the weight of the step (:func:`_step_weight`).  Before: the
    storage solve had no nodeBalance_eq row for it, so no price reached the child."""
    from flextool.engine.solve._orchestration._highs_options import _LEGACY_DEFAULT_OBJECTIVE_SCALE as s_obj

    assert nested["invest_24h"].flex_data.nodeCoarse is None          # 12 h < 24 h: not coarse
    parent = nested["storage_fullYear_6h"]
    fd = parent.flex_data
    assert utf8(fd.nodeCoarse)["n"].to_list() == ["store_12h"]
    price = _handed(nested, "fix_storage_price", "store_12h")
    dual = {tuple(k.split(",")): v for k, v in parent.solution.constraint_dual("nodeBalanceCoarse_eq").iter_rows()}
    step_of = {(d, t): b for n, d, b, t in utf8(fd.node_coarse_step).iter_rows() if n == "store_12h"}
    weight = _step_weight(fd)
    assert price == {(d, t): pytest.approx(dual[("store_12h", d, step_of[(d, t)])] / s_obj / weight(d, t), rel=1e-9, abs=1e-9)
                     for d, t in price}
    assert any(price.values())


def test_nested_fix_price_values_the_end_of_a_roll(nested) -> None:
    """store_price: a roll's reference price of a period is the storage solve's price at the parent step that holds the
    period's last step in the roll.  The objective values the state there at −price × state_unitsize × weight, only in the
    roll's last period:

    * roll 0 ends at p2020 t0036, inside the period (item 134: such a roll valued its end state at 0 and emptied the
      battery for free); its parent step is t0031 (6-h steps);
    * roll 2 holds the end of p2020 (t0072, parent t0067), without a value, and ends at p2025 t0012 (parent t0007);
    * roll 5 ends with the run at p2025 t0072.

    Before: the matching map reached only the disk, the reference-price derive (which reads the Provider) saw none, and
    every roll got 0."""
    price = _handed(nested, "fix_storage_price", "store_price")
    for k, ends in {0: [("p2020", "t0036", "t0031")], 2: [("p2020", "t0072", "t0067"), ("p2025", "t0012", "t0007")],
                    5: [("p2025", "t0072", "t0067")]}.items():
        fd = _roll(nested, k)
        assert utf8(fd.dt).row(-1) == ends[-1][:2]
        ref = dict(utf8(fd.p_storage_state_reference_price.frame).filter(pl.col("n") == "store_price").select("d", "value").iter_rows())
        m = build(fd).canonicalise()
        obj = dict(zip(m.col_names, map(float, m.col_obj)))
        su = float(utf8(fd.p_state_unitsize.frame).filter(pl.col("n") == "store_price")["value"][0])
        for d, t, upper in ends:
            assert _parent_step(fd, d, t) == upper, (k, d)
            want = price[(d, upper)]
            assert want > 0.0 and ref[d] == pytest.approx(want, rel=1e-12), (k, d)
            value = -want * su * _step_weight(fd)(d, t) if (d, t) == ends[-1][:2] else 0.0
            assert obj[f"v_state[store_price,{d},{t}]"] == pytest.approx(value, rel=1e-9), (k, d)


def test_nested_fix_quantity_fixes_a_period_end_inside_a_roll(nested) -> None:
    """store_level: roll 2 (p2020 t0049 - p2025 t0012) holds the end of p2020.  Its state there is fixed to the storage
    solve's level at the matched parent step, the handed fix_storage_quantity (MWh), and its horizon end keeps its
    own row (item 151: only the horizon end was fixed, so a roll could drain the battery by a period's end)."""
    handed = _handed(nested, "fix_storage_quantity", "store_level")
    fd = _roll(nested, 2)
    assert (utf8(fd.dt).row(0), utf8(fd.dt).row(-1)) == (("p2020", "t0049"), ("p2025", "t0012"))
    rows = row_bounds(build(fd), "node_balance_fix_quantity_eq_lower", "store_level,")
    ends = {(d, t): handed[(d, _parent_step(fd, d, t))] for d, t in (("p2020", "t0072"), ("p2025", "t0012"))}
    assert all(level > 0.0 for level in ends.values())
    assert rows == {f"node_balance_fix_quantity_eq_lower[store_level,{d},{t}]": pytest.approx((level, level), rel=1e-9)
                    for (d, t), level in ends.items()}


def test_group_step_relative_to_solve_step(caplog, monkeypatch) -> None:
    """Coarse means longer than the solve's step: a group step equal to the solve's step is not coarse (silently),
    a shorter one is not coarse with a warning, a longer one that is not a multiple raises."""
    from flextool.engine.preprocess.params import _coarse

    monkeypatch.setattr(_coarse, "_WARNED", set())
    caplog.set_level(logging.WARNING)
    groups = {"n1": "eq", "n2": "short", "n3": "long"}
    steps = {"default": 2.0, "eq": 2.0, "short": 1.0, "long": 6.0}
    assert _coarse.coarse_groups(groups, steps, 2.0) == {"long": 6.0}
    assert [r.message for r in caplog.records if "'short'" in r.message]
    assert not [r.message for r in caplog.records if "'eq'" in r.message]
    with pytest.raises(FlexToolConfigError, match="not a multiple"):
        _coarse.coarse_groups({"n": "odd"}, {"odd": 5.0}, 2.0)
