"""Where the storage chain starts and ends across solves (fix_start, the carry between solves, fix_end).

* ``bind_within_timeblock`` + ``fix_start`` pins the state the first step starts from: the wrap target of the first
  step (the last step of the first timeblock), not the state at the end of the first step.
* Later solves and rolls continue from the realised state; fix_start only where a level first appears.
* ``fix_end`` / ``fix_start_end`` pin the last step of the entire model, in every sub-solve whose horizon holds it
  (owner decision Q-c15f-D); an upper-level nested fix_quantity / fix_usage at that step wins.  The horizon-end reference value yields to any nested fix.
* ``fix_start_end`` ignores the storage_binding_method: a cyclic node chains forward, a bind_intraperiod_blocks node
  keeps its blocks and chains them forward.

Databases: ``tests/fixtures/tests.json`` / ``stochastics.json`` plus an override alternative (never a checked-in
sqlite).
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.preprocess import _provider_keys as K
from tests._support.provider import record_totals
from tests.db_utils import storage_rows
from tests.engine._lp_rows import row_bounds, row_terms
from tests.engine._unit_db import RunCache, b64, build, make_db, run, time_map, utf8

REPO = Path(__file__).resolve().parents[2]
PIN = "storage_state_start_binding_cyclic_period"
BARE = "storage_state_start_binding"
WIND_BATTERY = ["init", "west", "wind", "battery"]
FULLYEAR_ROLL = ["init", "west", "battery", "wind", "fullYear", "dispatch_fullYear_roll"]
NESTED = ["init", "west", "coal", "coal_invest", "wind", "wind_invest", "battery", "battery_invest",
          "invest_solveSequence_5weeks", "invest_allYears_5weeks", "fullYear", "dispatch_fullYear_roll",
          "storage_fullYear_6h", "invest_24h", "bind_battery_forward", "unlimited_investment"]


# The chains two tests solve alike share one run (read only); ``_shared`` is never called under a monkeypatch.
_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _shared(tmp_path_factory, *, alt: str, base_chain: list[str], values: list) -> dict:
    """``run`` of the model, shared within the module."""
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=base_chain)
    assert steps, "run_chain_from_db produced no orchestration steps"
    for step in steps.values():
        assert step.solution is not None, "solve produced no solution"
    return steps


def _f(x: float) -> list:
    return b64(x, "float")


def _s(x: str) -> list:
    return b64(x, "str")


def _bare(pb, node: str) -> dict:
    """Rows of the exact family storage_state_start_binding (row_terms is a prefix match)."""
    return {k: v for k, v in row_terms(pb, BARE, f"{node},").items() if k.startswith(f"{BARE}[")}


def _lag_of_first(fd, node: str, col: str = "t_previous_within_timeset") -> set[tuple[str, str]]:
    first = utf8(fd.nodeState_first_dt).filter(pl.col("n") == node).select("d", "t")
    lag = utf8(fd.dtttdt).join(first, on=["d", "t"], how="inner")
    return {(d, t) for d, t in lag.select("d", col).iter_rows()}


def _state_mwh(step, node: str) -> dict[str, float]:
    su = float(utf8(step.flex_data.p_state_unitsize.frame).filter(pl.col("n") == node)["value"][0])
    rows = utf8(step.solution.value("v_state")).filter(pl.col("n") == node)
    return {t: v * su for t, v in rows.select("t", "value").iter_rows()}


# ---------------------------------------------------------------------------
# bind_within_timeblock + fix_start (N8)
# ---------------------------------------------------------------------------


def test_timeblock_fix_start_pins_the_state_the_first_step_starts_from(tmp_path_factory):
    """wind_battery (y2020_2day_dispatch: p2020 t0001–t0048, one timeblock), battery bind_within_timeblock +
    fix_start 0.1 (existing 50 MWh, so 5 MWh), no self-discharge, inverter capacity 0 (the battery has no flows),
    inflow +10 MWh at t0001 and −10 MWh at t0003.

    The first step's state change is S[t0001] − S[t0048] (t0048 = its wrap target in the timeblock), so the start
    state is S[t0048] = 5 and the balance gives S[t0001] = S[t0002] = 5 + 10 = 15, S[t0003..t0048] = 15 − 10 = 5:
    no slack.  Before, the pin sat on S[t0001] = 5, which needs S[t0048] = −5: the balance needed slack."""
    url, scen = make_db(tmp_path_factory, alt="sse_tb", base_chain=WIND_BATTERY, values=[
        ["storage", "battery", "self_discharge_loss", _f(0.0)],
        ["node", "battery", "inflow", time_map({"t0001": 10.0, "t0003": -10.0}, 0.0)],
        ["connection", "battery_inverter", "existing", _f(0.0)]])
    step = list(run(tmp_path_factory, url, scen).values())[-1]
    fd = step.flex_data
    assert _lag_of_first(fd, "battery") == {("p2020", "t0048")}
    pb = build(fd)
    assert set(row_terms(pb, PIN, "battery,")) == {f"{PIN}[battery,p2020,t0048]"}
    assert not _bare(pb, "battery")
    lo, hi = row_bounds(pb, PIN, "battery,")[f"{PIN}[battery,p2020,t0048]"]
    su = float(utf8(fd.p_state_unitsize.frame).filter(pl.col("n") == "battery")["value"][0])
    assert lo == pytest.approx(0.1 * 50.0 / su) and hi == pytest.approx(lo)
    state = _state_mwh(step, "battery")
    assert state["t0048"] == pytest.approx(5.0, abs=1e-7)
    assert state["t0001"] == pytest.approx(15.0, abs=1e-7)
    assert state["t0002"] == pytest.approx(15.0, abs=1e-7)
    assert state["t0003"] == pytest.approx(5.0, abs=1e-7)
    for slack in ("vq_state_up", "vq_state_down"):
        rows = utf8(step.solution.value(slack)).filter(pl.col("n") == "battery")
        assert rows["value"].abs().max() == pytest.approx(0.0, abs=1e-9), slack


def test_timeblock_fix_start_rolling_pins_the_end_of_the_rolls_timeblock_part(tmp_path_factory):
    """fullYear_roll with horizon 36 h / jump 24 h: the first roll holds t0001–t0036 of the fullYear timeblock, so its
    first step wraps to t0036 (the end of the timeblock's part in the roll) and fix_start is pinned there.  Later
    rolls are cyclic continuation rolls: no pin (and no carry, #119)."""
    url, scen = make_db(tmp_path_factory, alt="sse_tb_roll", base_chain=FULLYEAR_ROLL, values=[
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)]])
    steps = list(run(tmp_path_factory, url, scen).values())
    assert len(steps) > 2
    fd0 = steps[0].flex_data
    assert _lag_of_first(fd0, "battery") == {("p2020", "t0036")}
    pb0 = build(fd0)
    assert set(row_terms(pb0, PIN, "battery,")) == {f"{PIN}[battery,p2020,t0036]"}
    assert not _bare(pb0, "battery")
    for step in steps[1:3]:
        pb = build(step.flex_data)
        assert not row_terms(pb, PIN, "battery,") and not _bare(pb, "battery")


def _stochastic_db(tmp_path_factory, alt: str, values: list) -> tuple[str, str]:
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db
    from tests.engine.test_cyclic_fix_start import _lp_snapshot

    data = json.loads((REPO / "tests" / "fixtures" / "stochastics.json").read_text())
    data = _lp_snapshot()._overlay(data, name=alt, base="2_day_stochastic_dispatch", values=values)
    work = tmp_path_factory.mktemp(alt)
    (work / "f.json").write_text(json.dumps(data))
    url = json_to_db(work / "f.json", work / "f.sqlite")
    migrate_database(url)
    return url, alt


def test_timeblock_fix_start_stochastic_pins_in_the_trunk(tmp_path_factory):
    """2_day_stochastic_dispatch, hydro_reservoir bind_within_timeblock + fix_start 0.5: the timeblock lag stays in
    its period, so each first step of the solve (the trunk's and each forecast branch's) is pinned at the wrap
    target inside its own period, and the solve is optimal."""
    from flextool.engine import run_chain_from_db

    url, scen = _stochastic_db(tmp_path_factory, "sse_tb_stoch", [
        ["storage", "hydro_reservoir", "storage_binding_method", "bind_within_timeblock"],
        ["storage", "hydro_reservoir", "storage_start_end_method", "fix_start"],
        ["storage", "hydro_reservoir", "storage_state_start", 0.5]])
    steps = list(run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("sse_tb_stoch_w"),
                                   keep_solutions=True).values())
    assert all(s.solution.optimal for s in steps)
    fd = steps[0].flex_data
    first = utf8(fd.nodeState_first_dt).filter(pl.col("n") == "hydro_reservoir").select("d", "t")
    lag = utf8(fd.dtttdt).join(first, on=["d", "t"], how="inner")
    assert lag.height == first.height > 1
    want = {(d, t) for d, t in lag.select("d", "t_previous_within_timeset").iter_rows()}
    assert {d for d, _t in want} == set(first["d"].to_list())
    got = set(row_terms(build(fd), PIN, "hydro_reservoir,"))
    assert got == {f"{PIN}[hydro_reservoir,{d},{t}]" for d, t in want}


def test_timeblock_fix_start_yields_to_a_nested_fix_at_the_wrap_target(tmp_path_factory):
    """Nested invest → storage → dispatch (36 h / 24 h) with nested fix_quantity and the battery
    bind_within_timeblock + fix_start.  The first dispatch roll holds t0001–t0036 of the fullYear timeblock: its wrap
    target is t0036, the step where node_balance_fix_quantity_eq_lower fixes the state to the storage solve's.  The
    upper value wins: the roll has the fix row and no start pin on that variable, and it solves."""
    url, scen = make_db(tmp_path_factory, alt="sse_tb_nested", base_chain=NESTED, values=[
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)],
        ["storage", "battery", "storage_nested_method", _s("fix_quantity")],
        ["storage", "battery", "storage_binding_method", _s("bind_within_timeblock")]])
    steps = run(tmp_path_factory, url, scen)
    roll0 = steps["dispatch_fullYear_roll_roll_0"]
    assert roll0.solution.optimal
    fd = roll0.flex_data
    assert _lag_of_first(fd, "battery") == {("p2020", "t0036")}
    pb = build(fd)
    assert set(row_terms(pb, "node_balance_fix_quantity_eq_lower", "battery,")) == {
        "node_balance_fix_quantity_eq_lower[battery,p2020,t0036]"}
    assert not row_terms(pb, PIN, "battery,")
    assert not _bare(pb, "battery")
    # The storage solve itself (no nested fix above it) keeps its start pin at its own wrap target.
    fd_storage = steps["storage_fullYear_6h"].flex_data
    assert set(row_terms(build(fd_storage), PIN, "battery,")) == {
        f"{PIN}[battery,{d},{t}]" for d, t in _lag_of_first(fd_storage, "battery")}


# ---------------------------------------------------------------------------
# Later solves continue from the realised state; fix_start only where a level first appears (N5)
# ---------------------------------------------------------------------------

SEQ = ["init", "west", "wind", "wind_invest", "battery", "battery_invest", "5weeks", "lifetime_choice",
       "invest_solveSequence_5weeks", "lifetime_renew"]
MULTI_INVEST = ["init", "west", "coal", "coal_invest", "wind", "wind_invest", "battery", "battery_invest", "5weeks",
                "invest_solveSequence_5weeks", "invest_allYears_5weeks", "fullYear", "dispatch_fullYear_roll",
                "storage_fullYear_6h", "invest_oneYear4Times_5weeks", "bind_battery_forward",
                "invest_twoYears4Times_5weeks", "unlimited_investment"]
NO_LOSS = ["storage", "battery", "self_discharge_loss", b64(0.0, "float")]


def _su(fd, node: str = "battery") -> float:
    return float(utf8(fd.p_state_unitsize.frame).filter(pl.col("n") == node)["value"][0])


def _realised_end(step, node: str = "battery") -> float:
    """State (MWh) of ``node`` at the solve's last realised step, read from its own solution."""
    end = step.realized_end.roll_end_step
    d, t = str(end["period"][0]), str(end["step"][0])
    v = utf8(step.solution.value("v_state")).filter((pl.col("n") == node) & (pl.col("d") == d) & (pl.col("t") == t))
    assert v.height == 1, (d, t)
    return float(v["value"][0]) * _su(step.flex_data, node)


def _first_row(step, node: str = "battery") -> tuple[dict, tuple[float, float], tuple[str, str]]:
    """The node's first-step nodeBalance_eq row: (terms, bounds, (d, t))."""
    fd = step.flex_data
    first = utf8(fd.nodeState_first_dt).filter(pl.col("n") == node).sort("d", "t").select("d", "t").rows()
    assert len(first) == 1, first
    d, t = first[0]
    name = f"nodeBalance_eq[{node},{d},{t}]"
    pb = build(fd)
    return row_terms(pb, "nodeBalance_eq", f"{node},{d},{t}")[name], \
        row_bounds(pb, "nodeBalance_eq", f"{node},{d},{t}")[name], (d, t)


def _carry(fd, node: str = "battery") -> "float | None":
    if fd.p_roll_continue_state is None:
        return None
    hit = utf8(fd.p_roll_continue_state.frame).filter(pl.col("n") == node)
    return float(hit["value"][0]) if hit.height else None


def _assert_continues(step, prev, node: str = "battery") -> None:
    """``step`` starts from ``prev``'s realised end state: the carry is that state, the first-step row has −su on the
    first state and the bound −carry (no self-discharge, no inflow on the node), and no fix_start terms."""
    want = _realised_end(prev, node)
    assert _carry(step.flex_data, node) == pytest.approx(want, abs=1e-9)
    terms, (lo, hi), (d, t) = _first_row(step, node)
    su = _su(step.flex_data, node)
    assert terms[f"v_state[{node},{d},{t}]"] == pytest.approx(-su)
    assert not [c for c in terms if c.startswith(("v_invest_n", "v_divest_n"))], terms
    assert lo == pytest.approx(-want, abs=1e-9) and hi == pytest.approx(lo)


_SEQ_FORWARD = [["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
                ["storage", "battery", "storage_solve_horizon_method", _s("free")], NO_LOSS]


def test_sequence_forward_carries_realized_state(tmp_path_factory):
    """Manual 4-solve sequence (y2020 → y2035, one realised period each), battery bind_forward_only + fix_start 0.1,
    horizon free, no self-discharge.  Each later solve starts from the state its predecessor realised at its last
    realised step (fix_start is for the first step of the whole model only, reference/storages.md).  Before, each solve was
    re-pinned to 0.1·(50 + invested) = 85 MWh: the first-step row carried the invest column and bound −5."""
    steps = list(_shared(tmp_path_factory, alt="sse_seq_fo", base_chain=SEQ, values=_SEQ_FORWARD).values())
    assert [s.solve_name for s in steps] == ["y2020_5week", "y2025_5week", "y2030_5week", "y2035_5week"]
    first = steps[0].flex_data
    assert _carry(first) is None
    terms, (lo, _hi), _ = _first_row(steps[0])
    assert [c for c in terms if c.startswith("v_invest_n")], "y2020 starts from fix_start (with investment)"
    assert lo == pytest.approx(-0.1 * 50.0)
    for prev, step in zip(steps, steps[1:]):
        _assert_continues(step, prev)
        assert not _bare(build(step.flex_data), "battery")


def test_sequence_cyclic_no_repin(tmp_path_factory):
    """The golden sequence (battery bind_within_timeblock + fix_start 0.1): y2020 has the start pin at its wrap
    target; y2025–y2035 have a realised state before them, so no pin, and no carry either (a cyclic node cycles
    within its solve, #119).  Before, every solve was re-pinned."""
    url, scen = make_db(tmp_path_factory, alt="sse_seq_tb", base_chain=SEQ, values=[])
    steps = list(run(tmp_path_factory, url, scen).values())
    assert set(row_terms(build(steps[0].flex_data), PIN, "battery,")) == {f"{PIN}[battery,p2020,t0004]"}
    for step in steps[1:]:
        fd = step.flex_data
        assert _carry(fd) is not None
        pb = build(fd)
        assert not row_terms(pb, PIN, "battery,") and not _bare(pb, "battery")
        terms, (lo, hi), _ = _first_row(step)
        assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0, abs=1e-12)


def _nested_rolling_parent(tmp_path_factory, alt: str) -> dict:
    """Rolling storage solve (48 h / 24 h, 6-h steps) containing a rolling dispatch (12 h / 6 h); battery
    bind_forward_only + fix_start 0.1, use_reference_value 0.4, no nested fix, no self-discharge."""
    return _shared(tmp_path_factory, alt=alt, base_chain=NESTED, values=[
        ["solve", "storage_fullYear_6h", "solve_mode", _s("rolling_window")],
        ["solve", "storage_fullYear_6h", "rolling_solve_horizon", _f(48.0)],
        ["solve", "storage_fullYear_6h", "rolling_solve_jump", _f(24.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(12.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(6.0)],
        ["storage", "battery", "storage_solve_horizon_method", _s("use_reference_value")],
        ["storage", "battery", "storage_nested_method", _s("fix_nothing")], NO_LOSS])


def test_nested_child_under_later_parent_roll_carries(tmp_path_factory):
    """The first dispatch roll under storage roll 1 (dispatch roll 4, p2020 t0025) continues from the state the
    dispatch realised last (roll 3, ending at t0024), as the other dispatch rolls do.  Before it had neither the carry
    nor fix_start: its first state was free (free energy up to the capacity)."""
    steps = _nested_rolling_parent(tmp_path_factory, "sse_nest_roll")
    names = list(steps)
    s1 = names.index("storage_fullYear_6h_roll_1")
    child, prev = steps[names[s1 + 1]], steps[names[s1 - 1]]
    assert names[s1 + 1] == "dispatch_fullYear_roll_roll_4" and names[s1 - 1] == "dispatch_fullYear_roll_roll_3"
    assert _first_row(child)[2] == ("p2020", "t0025")
    _assert_continues(child, prev)
    assert not _bare(build(child.flex_data), "battery")


def test_nested_first_roll_keeps_fix_start(tmp_path_factory):
    """Same chain: the invest solve, storage roll 0 and dispatch roll 0 are the first of their levels and start from
    fix_start (0.1 of the built capacity, bound −0.1·existing in the rolls); dispatch rolls 1–3 continue from the
    previous roll; storage roll 1 continues from the dispatch realised below it (roll 3: the upward feedback)."""
    steps = _nested_rolling_parent(tmp_path_factory, "sse_nest_first")
    for name in ("storage_fullYear_6h_roll_0", "dispatch_fullYear_roll_roll_0"):
        fd = steps[name].flex_data
        assert _carry(fd) is None, name
        existing = float(utf8(fd.p_state_existing_capacity.frame)
                         .filter((pl.col("n") == "battery") & (pl.col("d") == "p2020"))["value"][0])
        _terms, (lo, hi), _ = _first_row(steps[name])
        assert lo == pytest.approx(-0.1 * existing) and hi == pytest.approx(lo), name
    assert _carry(steps["invest_24h"].flex_data) is None
    for k in (1, 2, 3):
        _assert_continues(steps[f"dispatch_fullYear_roll_roll_{k}"], steps[f"dispatch_fullYear_roll_roll_{k - 1}"])
    _assert_continues(steps["storage_fullYear_6h_roll_1"], steps["dispatch_fullYear_roll_roll_3"])


def test_nested_multi_instance_levels_continue(tmp_path_factory):
    """Invest solve split per period (invest_5weeks_p20xx ⊃ storage_fullYear_6h_p20xx ⊃ dispatch 36 h / 24 h).  Only
    the p2020 instances are the first of their levels; invest_p2025, storage_p2025 and the first p2025 dispatch roll
    continue from the state the last p2020 dispatch roll realised (owner rule: fix_start at the first step of a lower
    nested level, i.e. its first appearance).  Before, each period's instances were re-pinned to 0.1·capacity."""
    url, scen = make_db(tmp_path_factory, alt="sse_multi", base_chain=MULTI_INVEST, values=[
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)], NO_LOSS])
    steps = run(tmp_path_factory, url, scen)
    names = list(steps)
    inv25 = names.index("invest_5weeks_p2025")
    last_2020 = steps[names[inv25 - 1]]
    assert names[inv25 - 1].startswith("dispatch_fullYear_roll_roll_")
    assert _realised_end_period(last_2020) == "p2020"
    for name in ("invest_5weeks_p2020", "storage_fullYear_6h_p2020", "dispatch_fullYear_roll_roll_0"):
        assert _carry(steps[name].flex_data) is None, name
    for name in ("invest_5weeks_p2025", "storage_fullYear_6h_p2025", names[inv25 + 2]):
        assert _carry(steps[name].flex_data) == pytest.approx(_realised_end(last_2020), abs=1e-9), name
    assert names[inv25 + 1] == "storage_fullYear_6h_p2025"
    _assert_continues(steps[names[inv25 + 2]], last_2020)


def _realised_end_period(step) -> str:
    return str(step.realized_end.roll_end_step["period"][0])


def test_two_chains_in_one_process_start_from_fix_start(tmp_path_factory):
    """The carry registry is scoped to one cascade run: a second run in the same process starts from fix_start
    again (its first solve's first-step row equals the first run's), not from the first run's last state."""
    # The first run is test_sequence_forward_carries_realized_state's (an earlier cascade of this process when that
    # test ran first); the second is a fresh cascade of the same model in this process.
    a = list(_shared(tmp_path_factory, alt="sse_two", base_chain=SEQ, values=_SEQ_FORWARD).values())
    url, scen = make_db(tmp_path_factory, alt="sse_two", base_chain=SEQ, values=_SEQ_FORWARD)
    b = list(run(tmp_path_factory, url, scen).values())
    assert _realised_end(a[-1]) != pytest.approx(0.1 * 50.0)
    assert _carry(b[0].flex_data) is None
    assert _first_row(b[0]) == _first_row(a[0])


def test_stage_rolls_continue_from_the_previous_realization_roll(tmp_path_factory):
    """The rolling two-stage market design of rolling_separate_dispatch (stochastic stage rolls 48 h / 24 h, each
    followed by the realization stage's roll over the jump), hydro_reservoir made a bind_forward_only storage with
    fix_start 0.5.  The first roll of each stage starts from fix_start; every later roll of both stages continues
    from the state the previous realization roll realised (the stochastic stage realises nothing itself).  A
    realization roll never starts from its own stochastic roll's state."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db
    from tests.engine.test_cyclic_fix_start import _lp_snapshot

    data = json.loads((REPO / "tests" / "fixtures" / "rolling_separate_dispatch.json").read_text())
    # The storage data hydro_reservoir carried in the fixture's system alternative before data version 85 (an
    # existing 5000 MWh, fix_start 0.5, reference value 0.5), which v85 dropped because it was never a storage there;
    # its node_type storage is now a balance node with that storage.
    s_ents, s_vals = storage_rows("hydro_reservoir", unit_size_energy=5000.0, number_of_existing_storages=1.0,
                                  storage_start_end_method="fix_start", storage_state_start=0.5,
                                  storage_state_reference_value=0.5)
    data = _lp_snapshot()._overlay(data, name="sse_rsd", base="rolling_separate_dispatch", entities=s_ents, values=[
        ["node", "hydro_reservoir", "node_type", "balance"], *s_vals,
        ["storage", "hydro_reservoir", "storage_binding_method", "bind_forward_only"],
        ["storage", "hydro_reservoir", "storage_solve_horizon_method", "free"]])
    work = tmp_path_factory.mktemp("sse_rsd")
    (work / "f.json").write_text(json.dumps(data))
    url = json_to_db(work / "f.json", work / "f.sqlite")
    migrate_database(url)
    steps = run_chain_from_db(url, "sse_rsd", work_folder=work / "w", keep_solutions=True)
    names = list(steps)
    sib = [n for n in names if n.startswith("1week_rolling_dispatch_roll_")]
    uc = [n for n in names if n.startswith("1week_rolling_uc_roll_")]
    assert len(sib) + len(uc) == len(names), names
    assert len(sib) == len(uc) > 2, names
    node = "hydro_reservoir"
    for name in (uc[0], sib[0]):
        fd = steps[name].flex_data
        assert _carry(fd, node) is None, name
        assert utf8(fd.storage_fix_start)["n"].to_list() == [node]
    for k in range(1, len(uc)):
        want = _realised_end(steps[sib[k - 1]], node)
        for name in (uc[k], sib[k]):
            assert _carry(steps[name].flex_data, node) == pytest.approx(want, abs=1e-6), (name, k)


def _rp_sequence(tmp_path_factory, alt: str, second_rp: bool) -> list:
    """y2020_5week → y2025_5week, battery bind_forward_only_blended_weights + fix_start 0.1, horizon free, no loss.
    y2020 runs on a representative-period timeset (blocks t0001 and t0009, 4 h each, both representing base period
    t0001); y2025 on the same (``second_rp``) or on the chronological 5weeks timeset (the battery is then downgraded
    to bind_forward_only)."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db
    from tests.engine.test_cyclic_fix_start import _lp_snapshot

    snap = _lp_snapshot()
    rpw = {"type": "map", "index_type": "str", "index_name": "base_period", "rank": 1,
           "data": [["t0001", {"type": "map", "index_type": "str", "index_name": "representative_period", "rank": 1,
                               "data": [["t0001", 0.5], ["t0009", 0.5]]}]]}
    second = "rpw" if second_rp else "5weeks"
    data = json.loads((REPO / "tests" / "fixtures" / "tests.json").read_text())
    data = snap._overlay(data, name=alt, base=["init", "west", "wind", "battery", "5weeks",
                                               "invest_solveSequence_5weeks"],
                         entities=[["timeset", "rpw"]], values=[
        ["timeset", "rpw", "timeline", "y2020"],
        ["timeset", "rpw", "timeset_duration", snap._pmap({"t0001": 4.0, "t0009": 4.0}, "time")],
        ["timeset", "rpw", "representative_period_weights", rpw],
        ["model", "flexTool", "solves", {"type": "array", "value_type": "str", "index_name": "sequence_index",
                                         "data": ["y2020_5week", "y2025_5week"]}],
        ["solve", "y2020_5week", "period_timeset", snap._pmap({"p2020": "rpw", "p2025": "rpw"})],
        ["solve", "y2025_5week", "period_timeset", snap._pmap({"p2025": second, "p2030": second})],
        ["storage", "battery", "storage_binding_method", "bind_forward_only_blended_weights"],
        ["storage", "battery", "storage_solve_horizon_method", "free"],
        ["storage", "battery", "self_discharge_loss", 0.0]])
    work = tmp_path_factory.mktemp(alt)
    (work / "f.json").write_text(json.dumps(data))
    url = json_to_db(work / "f.json", work / "f.sqlite")
    migrate_database(url)
    steps = list(run_chain_from_db(url, alt, work_folder=work / "w", keep_solutions=True).values())
    assert [s.solve_name for s in steps] == ["y2020_5week", "y2025_5week"]
    assert "battery" in utf8(steps[0].flex_data.nodeState_rp)["n"].to_list()
    return steps


def _chain_end(step, node: str = "battery") -> float:
    """The level (MWh) of ``node``'s base-period chain at the end of the solve's last realised period."""
    d = str(step.realized_end.roll_end_step["period"][0])
    v = utf8(step.solution.value("v_state_inter")).filter((pl.col("n") == node) & (pl.col("d") == d)).sort("b")
    return float(v["value"][-1]) * _su(step.flex_data, node)


def test_representative_period_node_continues_its_chain_from_the_carry(tmp_path_factory):
    """rp → rp: y2020 hands over the battery's chain level at the end of its realised period (v_state_inter, the
    chronological level; not the state at its last realised step, which lies inside a representative block), and
    y2025's base-period chain starts from it (rp_inter_period_start_carry, owner decision).  The block-internal
    states keep their free offsets (no carry term in the block balance) and fix_start does not re-pin the node; the
    carried start is not a decision, so no matching end applies to it.  The first rp solve pins the start of its
    chain at fix_start (rp_inter_period_start_fix).  Before, y2025's chain started free and ended at least there."""
    steps = _rp_sequence(tmp_path_factory, "sse_rp_rp", second_rp=True)
    fd = steps[1].flex_data
    assert "battery" in utf8(fd.nodeState_rp)["n"].to_list()
    carry = _carry(fd)
    assert carry == pytest.approx(_chain_end(steps[0]), abs=1e-9)
    pb = build(fd)
    first = build(steps[0].flex_data)
    assert row_terms(first, "rp_inter_period_start_fix", "battery,"), "the first rp solve pins its chain start"
    assert not _bare(first, "battery")
    assert not row_terms(pb, "rp_inter_period_start_fix", "battery,")
    assert not row_terms(pb, "rp_inter_period_end_match", "battery,")
    bounds = row_bounds(pb, "rp_inter_period_start_carry", "battery,")
    assert bounds and all(lo == pytest.approx(carry) and hi == pytest.approx(carry) for lo, hi in bounds.values())
    assert not _bare(pb, "battery") and not row_terms(pb, PIN, "battery,")
    rows, bounds = row_terms(pb, "nodeBalance_eq", "battery,"), row_bounds(pb, "nodeBalance_eq", "battery,")
    firsts = utf8(fd.rp_block_first).select("d", "t").unique().rows()
    assert firsts
    for d, t in firsts:
        name = f"nodeBalance_eq[battery,{d},{t}]"
        assert f"v_state_rp_start[battery,{d},{t}]" in rows[name]
        assert bounds[name] == (pytest.approx(0.0, abs=1e-12), pytest.approx(0.0, abs=1e-12)), name


def test_representative_period_node_downgraded_later_continues(tmp_path_factory):
    """rp → chronological: in y2025 the battery is downgraded to bind_forward_only and continues from the level
    y2020's chain reached at the end of its realised period (v_state_inter; before: the state at its last realised
    step, inside a representative block).  Before that, y2025 was re-pinned to fix_start."""
    steps = _rp_sequence(tmp_path_factory, "sse_rp_chrono", second_rp=False)
    fd = steps[1].flex_data
    assert fd.nodeState_rp is None or "battery" not in utf8(fd.nodeState_rp)["n"].to_list()
    assert "battery" in utf8(fd.storage_bind_forward_only)["n"].to_list()
    want = _chain_end(steps[0])
    assert _carry(fd) == pytest.approx(want, abs=1e-9)
    terms, (lo, hi), (d, t) = _first_row(steps[1])
    assert terms[f"v_state[battery,{d},{t}]"] == pytest.approx(-_su(fd))
    assert lo == pytest.approx(-want, abs=1e-9) and hi == pytest.approx(lo)


def test_self_discharge_output_of_a_continuing_solve(tmp_path_factory):
    """Forward sequence with self_discharge_loss 0.05: the written loss of y2025's first step is α·S·su + β·carry,
    the carry being y2020's realised end (the writer decides the start of the chain as the model does: the step
    starts from the carry, not from fix_start)."""
    from flextool.engine import run_chain_from_db
    from tests.engine.test_self_discharge import _ab, _reported

    url, scen = make_db(tmp_path_factory, alt="sse_sd", base_chain=SEQ, values=[
        ["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
        ["storage", "battery", "storage_solve_horizon_method", _s("free")],
        ["storage", "battery", "self_discharge_loss", _f(0.05)]])
    wf = tmp_path_factory.mktemp("sse_sd_wf")
    steps = list(run_chain_from_db(url, scen, work_folder=wf, keep_solutions=True).values())
    prev, step = steps[0], steps[1]
    carry = _realised_end(prev)
    assert carry > 1.0
    assert _carry(step.flex_data) == pytest.approx(carry, abs=1e-9)
    fd = step.flex_data
    d, t = utf8(fd.nodeState_first_dt).filter(pl.col("n") == "battery").row(0)[1:]
    dur = float(utf8(fd.p_step_duration.frame).filter((pl.col("d") == d) & (pl.col("t") == t))["value"][0])
    a, b = _ab(dur, 0.05)
    s = utf8(step.solution.value("v_state")).filter((pl.col("n") == "battery") & (pl.col("d") == d)
                                                     & (pl.col("t") == t))["value"][0] * _su(fd)
    assert _reported(wf, step.solve_name)[(d, t)] == pytest.approx(a * s + b * carry, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# The other roll-forward carriers of a nested dispatch roll (N14)
# ---------------------------------------------------------------------------


def _rows(frame, cols: list[str]) -> list[tuple]:
    if frame is None:
        return []
    f = frame.frame if hasattr(frame, "frame") else frame
    return sorted(utf8(f).select(cols).rows())


def _close(a: list[tuple], b: list[tuple]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x[:-1] != y[:-1] or abs(float(x[-1]) - float(y[-1])) > 1e-9:
            return False
    return True


def _hours(frame) -> dict[str, float]:
    return {str(d): float(h) for d, h in frame.select("period", "p_ladder_cum_sim_hours").rows()}


@pytest.mark.parametrize("parent", ["single", "rolling"])
def test_nested_dispatch_rolls_continue_commitment_ramps_and_totals(tmp_path_factory, monkeypatch, parent):
    """Nested invest → storage (single, or rolling 48 h / 24 h) → dispatch with coal unit commitment (linear,
    min_load 0.4, min_uptime 8 h, ramp 0.002).  Every dispatch roll after the first continues from the dispatch roll
    realised before it — also the first roll under a later storage roll: its committed online state, the ramp from
    that roll's last flow (when the steps are adjacent) and the min up time history.  Before, the parent solve's
    handoff (a storage solve realises no dispatch) was translated over these carriers in every nested dispatch roll,
    so each roll ≥ 1 restarted the commitment from its own cyclic wrap, ramped from nothing and forgot the min up time
    history.

    The running totals come from the run's realized timeline: the ``cum_sim_hours`` total after a dispatch roll is
    the total after the previous dispatch roll plus the hours the roll realises itself, also across the storage
    solve(s) in between (they realise nothing)."""
    vals = [["unit", "coal_plant", "startup_method", _s("linear")],
            ["unit", "coal_plant", "min_load", _f(0.4)],
            ["unit", "coal_plant", "min_uptime", _f(8.0)],
            # the min up time applies only with its minimum_time_method
            ["unit", "coal_plant", "minimum_time_method", _s("min_uptime")],
            ["unit__outputNode", ["coal_plant", "west"], "ramp_method", _s("ramp_limit")],
            ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_up", _f(0.002)],
            ["unit__outputNode", ["coal_plant", "west"], "ramp_speed_down", _f(0.002)],
            ["storage", "battery", "storage_nested_method", _s("fix_nothing")]]
    if parent == "single":
        vals += [["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
                 ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)]]
    else:
        vals += [["solve", "storage_fullYear_6h", "solve_mode", _s("rolling_window")],
                 ["solve", "storage_fullYear_6h", "rolling_solve_horizon", _f(48.0)],
                 ["solve", "storage_fullYear_6h", "rolling_solve_jump", _f(24.0)],
                 ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(12.0)],
                 ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(6.0)]]
    url, scen = make_db(tmp_path_factory, alt=f"sse_n14_{parent}", base_chain=NESTED, values=vals)
    totals = record_totals(monkeypatch)
    steps = run(tmp_path_factory, url, scen)
    rolls = [k for k in steps if k.startswith("dispatch_fullYear_roll_roll_")][:8]
    assert len(rolls) == 8
    ramp_checked = online_checked = 0
    for prev_name, name in zip(rolls, rolls[1:]):
        prev, fd = steps[prev_name].realized_end, steps[name].flex_data
        assert _close(_rows(fd.p_roll_continue_online, ["p", "value"]),
                      _rows(prev.roll_end_online, ["process", "value"])), name
        online_checked += 1
        assert _rows(fd.online_startup_history, ["p", "d", "t"]) == _rows(prev.online_history,
                                                                          ["process", "period", "step"]), name
        end = prev.roll_end_step.rows()[0][:2]
        first = _first_row(steps[name])[2]
        if end[0] == first[0] and int(first[1][1:]) == int(end[1][1:]) + 1:
            # Adjacent in the same period: the first step ramps from the previous roll's last realised flow.
            assert _rows(fd.dt_ramp_carry, ["d", "t", "d_previous", "t_previous"])[:1] == [(first[0], first[1], *end)]
            flow = [r[-1] for r in _rows(prev.roll_end_flow, ["process", "source", "sink", "value"])]
            assert [r[-1] for r in _rows(fd.p_roll_continue_flow, ["p", "source", "sink", "value"])] == \
                pytest.approx(flow, abs=1e-12)
            ramp_checked += 1
    assert online_checked == 7 and ramp_checked >= 4
    for prev_name, name in zip(rolls, rolls[1:]):
        fd = steps[name].flex_data
        realised = utf8(fd.realized_dispatch).select(pl.col("period").alias("d"), pl.col("step").alias("t"))
        own = (utf8(fd.p_step_duration.frame).join(realised, on=["d", "t"], how="inner")
               .group_by("d").agg(pl.col("value").sum()).rows())
        assert own and all(h > 0 for _d, h in own), name
        prior = _hours(totals[prev_name][K.HANDOFF_CUM_SIM_HOURS])
        assert prior and all(h > 0 for h in prior.values()), prev_name
        want = dict(prior)
        for d, h in own:
            want[d] = want.get(d, 0.0) + h
        got = _hours(totals[name][K.HANDOFF_CUM_SIM_HOURS])
        assert got == pytest.approx(want, abs=1e-9), name
    assert any(steps[r].realized_end.online_history is not None for r in rolls)
    if parent == "rolling":
        # The first roll under storage roll 1 and storage roll 1 itself (upward) continue from dispatch roll 3.
        names = list(steps)
        s1 = names.index("storage_fullYear_6h_roll_1")
        for name in (names[s1], names[s1 + 1]):
            assert _close(_rows(steps[name].flex_data.p_roll_continue_online, ["p", "value"]),
                          _rows(steps[names[s1 - 1]].realized_end.roll_end_online, ["process", "value"])), name


# ---------------------------------------------------------------------------
# fix_end / fix_start_end pin the model's last step in every sub-solve that holds it (N6, Q-c15f-D); the reference
# value yields to a nested fix (N11)
# ---------------------------------------------------------------------------

END = "storage_state_end_binding"
REF = "storage_state_solve_horizon_reference_value"
FIX_Q = "node_balance_fix_quantity_eq_lower"
FIX_U = "node_storage_usage_fix_le"


def _last_steps(fd, node: str = "battery") -> set[tuple[str, str]]:
    """(d, t) of nodeState_last_dt ∩ period_last for ``node``."""
    last = utf8(fd.nodeState_last_dt).filter(pl.col("n") == node)
    periods = set(utf8(fd.period_last)["d"].to_list())
    return {(d, t) for d, t in last.select("d", "t").iter_rows() if d in periods}


def _existing(fd, node: str, d: str) -> float:
    return float(utf8(fd.p_state_existing_capacity.frame)
                 .filter((pl.col("n") == node) & (pl.col("d") == d))["value"][0])


def test_fix_end_pins_the_last_step(tmp_path_factory):
    """wind_battery (y2020_2day_dispatch, p2020 t0001–t0048), battery bind_forward_only + fix_end with
    storage_state_end 0.3 and existing 50 MWh: the state at the end of t0048 is pinned to 0.3·50 = 15 MWh (bounds
    15/su in state units), with no start pin (fix_end fixes only the end).  Before, no row pinned the end and the
    state ended at 9.999 MWh."""
    url, scen = make_db(tmp_path_factory, alt="sse_end", base_chain=WIND_BATTERY, values=[
        ["storage", "battery", "storage_start_end_method", _s("fix_end")],
        ["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
        ["storage", "battery", "storage_state_end", _f(0.3)]])
    step = list(run(tmp_path_factory, url, scen).values())[-1]
    fd = step.flex_data
    assert _last_steps(fd) == {("p2020", "t0048")}
    pb = build(fd)
    rows = row_bounds(pb, END, "battery,")
    assert set(rows) == {f"{END}[battery,p2020,t0048]"}
    su = _su(fd)
    assert rows[f"{END}[battery,p2020,t0048]"] == (pytest.approx(0.3 * 50.0 / su), pytest.approx(0.3 * 50.0 / su))
    assert not _bare(pb, "battery") and not row_terms(pb, PIN, "battery,")
    assert _state_mwh(step, "battery")["t0048"] == pytest.approx(15.0, abs=1e-6)


def test_fix_end_only_in_the_last_roll(tmp_path_factory):
    """fullYear_roll (p2020–p2035, 72 h each) rolling 36 h / 24 h, battery bind_forward_only + fix_end 0.3: the
    model's last step is t0072 of p2035.  The second-last roll starts at p2035 t0025 and its 36 h horizon ends at
    t0060, so only the last roll (t0049–t0072) holds the model's last step: only it has the end row (at the end of
    p2035) and its realised end is 0.3 of the capacity; the earlier rolls end free."""
    url, scen = make_db(tmp_path_factory, alt="sse_end_roll", base_chain=FULLYEAR_ROLL, values=[
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)],
        ["storage", "battery", "storage_start_end_method", _s("fix_end")],
        ["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
        ["storage", "battery", "storage_state_end", _f(0.3)]])
    steps = list(run(tmp_path_factory, url, scen).values())
    assert len(steps) > 3
    for step in steps[:-1]:
        assert step.flex_data.storage_solve_at_model_end is False, step.solve_name
        assert not row_terms(build(step.flex_data), END, "battery,"), step.solve_name
    last = steps[-1]
    fd = last.flex_data
    assert fd.storage_solve_at_model_end is True
    assert {r.split("[", 1)[1].rstrip("]") for r in row_terms(build(fd), END, "battery,")} == {
        f"battery,{d},{t}" for d, t in _last_steps(fd)}
    assert {d for d, _t in _last_steps(fd)} == {"p2035"}
    assert _realised_end(last) == pytest.approx(0.3 * _existing(fd, "battery", "p2035"), abs=1e-6)


def test_fix_end_with_investment(tmp_path_factory):
    """wind_battery_invest (5weeks, battery invest_total ≤ 800 MWh), battery bind_forward_only + fix_end 0.5: the end
    row carries the built capacity, −0.5 on each v_invest_n column in service, so the realised end state is half of
    the existing plus the invested storage."""
    url, scen = make_db(tmp_path_factory, alt="sse_end_inv",
                        base_chain=["init", "west", "wind", "battery", "battery_invest", "5weeks"], values=[
        ["storage", "battery", "storage_start_end_method", _s("fix_end")],
        ["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
        ["storage", "battery", "storage_solve_horizon_method", _s("free")],
        ["storage", "battery", "storage_state_end", _f(0.5)]])
    step = list(run(tmp_path_factory, url, scen).values())[-1]
    fd = step.flex_data
    pb = build(fd)
    rows = row_terms(pb, END, "battery,")
    assert rows and set(rows) == {f"{END}[battery,{d},{t}]" for d, t in _last_steps(fd)}
    su = _su(fd)
    inv = utf8(step.solution.value("v_invest_n")).filter(pl.col("n") == "battery")
    invested = {d: v for d, v in inv.select("d", "value").iter_rows()}
    assert sum(invested.values()) > 1e-6, "the battery is built"
    for name, terms in rows.items():
        d, t = name[:-1].split(",")[-2:]
        cols = {c: v for c, v in terms.items() if c.startswith("v_invest_n[battery,")}
        assert cols and all(v == pytest.approx(-0.5) for v in cols.values()), terms
        built = sum(invested[c[:-1].split(",")[-1]] for c in cols)
        state = _state_mwh(step, "battery")[t]
        assert state == pytest.approx(0.5 * (_existing(fd, "battery", d) + built * su), rel=1e-7), (d, t)


@pytest.mark.parametrize("method", ["fix_quantity", "fix_usage", "fix_price"])
def test_fix_end_nested(tmp_path_factory, method):
    """Nested invest → storage → dispatch (36 h / 24 h), battery bind_forward_only + fix_start_end (end 0.3) and the
    given nested fix method.  The model's last step is t0072 of p2035.  The invest solve (24 h steps, the last one
    t0049–t0072) and the storage solve (6 h steps, the last one t0067–t0072) hold it and have the end row.  The last
    dispatch roll (t0049–t0072) holds it too: with fix_quantity / fix_usage the upper solve fixes its end step and wins
    (the fix row, no end row); a fix_price only values that end, so the end row stays.  Earlier dispatch rolls end
    before it and have no end row."""
    url, scen = make_db(tmp_path_factory, alt=f"sse_end_nest_{method}", base_chain=NESTED, values=[
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)],
        ["storage", "battery", "storage_start_end_method", _s("fix_start_end")],
        ["storage", "battery", "storage_state_end", _f(0.3)],
        ["storage", "battery", "storage_nested_method", _s(method)]])
    steps = run(tmp_path_factory, url, scen)
    rolls = [k for k in steps if k.startswith("dispatch_fullYear_roll_roll_")]
    assert len(rolls) > 3
    for name in ("invest_24h", "storage_fullYear_6h"):
        fd = steps[name].flex_data
        assert fd.storage_solve_at_model_end is True, name
        assert set(row_terms(build(fd), END, "battery,")) == {
            f"{END}[battery,{d},{t}]" for d, t in _last_steps(fd)} == {f"{END}[battery,p2035,{t}]" for t in (
                "t0049" if name == "invest_24h" else "t0067",)}, name
    for name in rolls[:-1]:
        assert steps[name].flex_data.storage_solve_at_model_end is False, name
        assert not row_terms(build(steps[name].flex_data), END, "battery,"), name
    last = steps[rolls[-1]]
    fd = last.flex_data
    assert fd.storage_solve_at_model_end is True
    pb = build(fd)
    ends = {f"battery,{d},{t}" for d, t in _last_steps(fd)}
    if method == "fix_price":
        assert {r.split("[", 1)[1][:-1] for r in row_terms(pb, END, "battery,")} == ends
        assert _realised_end(last) == pytest.approx(0.3 * _existing(fd, "battery", "p2035"), abs=1e-6)
    else:
        fam = FIX_Q if method == "fix_quantity" else FIX_U
        assert {r.split("[", 1)[1][:-1] for r in row_terms(pb, fam, "battery,")} == ends
        assert not row_terms(pb, END, "battery,")
    assert all(s.solution.optimal for s in steps.values())


def test_fix_end_stochastic(tmp_path_factory):
    """2_day_stochastic_dispatch, hydro_reservoir bind_forward_only + fix_end 0.4: each terminal branch period ends
    at the target, one row per terminal period, and each branch's end state is 0.4 of the existing 5000."""
    from flextool.engine import run_chain_from_db

    url, scen = _stochastic_db(tmp_path_factory, "sse_end_stoch", [
        ["storage", "hydro_reservoir", "storage_binding_method", "bind_forward_only"],
        ["storage", "hydro_reservoir", "storage_start_end_method", "fix_end"],
        ["storage", "hydro_reservoir", "storage_state_end", 0.4]])
    steps = list(run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("sse_end_stoch_w"),
                                   keep_solutions=True).values())
    assert all(s.solution.optimal for s in steps)
    step = next(s for s in steps if s.solve_name == "2day_dispatch")   # the branch periods' solve
    fd = step.flex_data
    node = "hydro_reservoir"
    ends = _last_steps(fd, node)
    assert len(ends) > 1 and len({d for d, _t in ends}) == len(ends)
    assert set(row_terms(build(fd), END, f"{node},")) == {f"{END}[{node},{d},{t}]" for d, t in ends}
    su = _su(fd, node)
    v = utf8(step.solution.value("v_state")).filter(pl.col("n") == node)
    for d, t in ends:
        got = float(v.filter((pl.col("d") == d) & (pl.col("t") == t))["value"][0]) * su
        assert got == pytest.approx(0.4 * _existing(fd, node, d), rel=1e-7), (d, t)


@pytest.mark.parametrize("method", ["fix_nothing", "fix_quantity", "fix_usage", "fix_price"])
def test_reference_value_yields_to_a_nested_fix(tmp_path_factory, method):
    """Nested invest → storage → dispatch (36 h / 24 h), battery bind_forward_only + use_reference_value 0.4 and the
    given nested fix method.  The storage solve fixes (or prices) every dispatch roll's end step, so with a nested fix
    no dispatch roll has the reference row (how_to/solve_sequences.md: the fixed storage value overrides the horizon end value); the
    fix sits at each roll end instead, and at the end of the period that a roll crossing into the next one starts in.  Without a nested fix (control) every roll end has the reference row.  The
    invest and storage solves have no upper fix and keep their reference rows; every solve is optimal.  Before, roll 0
    had both the fix row and the reference row on v_state[t0036] (20 vs the storage state) and was infeasible.  With
    fix_usage the storage solve leaves the battery idle in some windows (early p2025); those rolls still get the usage
    row, capped at 0 (how_to/solve_sequences.md: the summed usage equals the storage solve's over the same span) — before item 150 the
    handoff dropped zero usages, so those rolls had no cap and kept the reference row."""
    url, scen = make_db(tmp_path_factory, alt=f"sse_ref_{method}", base_chain=NESTED, values=[
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)],
        ["storage", "battery", "storage_solve_horizon_method", _s("use_reference_value")],
        ["storage", "battery", "storage_nested_method", _s(method)]])
    steps = run(tmp_path_factory, url, scen)
    assert all(s.solution.optimal for s in steps.values())
    rolls = [k for k in steps if k.startswith("dispatch_fullYear_roll_roll_")]
    assert len(rolls) > 3
    fixed_rolls = zero_caps = 0
    for name in rolls:
        fd = steps[name].flex_data
        pb = build(fd)
        ends = {f"battery,{d},{t}" for d, t in _last_steps(fd)}
        assert ends, name
        refs = {r.split("[", 1)[1][:-1] for r in row_terms(pb, REF, "battery,")}
        if method == "fix_nothing":
            assert refs == ends, name
            continue
        if method == "fix_price":
            assert not refs, name
            assert fd.ndt_fix_storage_price is not None, name
            fixed_rolls += 1
            continue
        # Every roll end has the upper fix and no reference row.  A fix_usage window in which the storage solve did
        # not use the battery still caps the roll's usage (at 0, item 150).
        fam = FIX_Q if method == "fix_quantity" else FIX_U
        fixed = {r.split("[", 1)[1][:-1] for r in row_terms(pb, fam, "battery,")}
        # A roll crossing into the next period is also fixed (fix_quantity) or capped (fix_usage, the cumulative cap)
        # at the end of the period it starts in: the upper solve fixes the end of every period the roll holds.
        every = {f"battery,{d},{t}" for d, t in utf8(fd.nodeState_last_dt).filter(pl.col("n") == "battery")
                 .select("d", "t").iter_rows()}
        assert ends <= every and fixed == every and not refs, (name, refs, fixed)
        fixed_rolls += 1
        if method == "fix_usage":
            zero_caps += sum(hi == 0.0 for _lo, hi in row_bounds(pb, FIX_U, "battery,").values())
    if method != "fix_nothing":
        assert fixed_rolls == len(rolls), (fixed_rolls, len(rolls))
    if method == "fix_usage":
        # The storage solve idles the battery in some windows (early p2025): those rolls are capped at 0.
        assert zero_caps > 0
    for name in ("invest_24h", "storage_fullYear_6h"):
        fd = steps[name].flex_data
        assert {r.split("[", 1)[1][:-1] for r in row_terms(build(fd), REF, "battery,")} == {
            f"battery,{d},{t}" for d, t in _last_steps(fd)}, name


INVEST_DISPATCH = ["init", "west", "wind", "battery", "battery_invest", "fullYear", "dispatch_fullYear_roll"]


def _end_row_holds(step, node: str = "battery", invest: bool = False) -> None:
    """The end row of ``step`` carries −state_end on every in-service v_invest_n column (``invest``: there are such
    columns) and its state is state_end·(existing + built·su) (storage_state_end 0.3)."""
    fd = step.flex_data
    rows = row_terms(build(fd), END, f"{node},")
    su = _su(fd, node)
    try:
        inv = utf8(step.solution.value("v_invest_n")).filter(pl.col("n") == node)
    except KeyError:  # a dispatch solve has no investment columns
        inv = None
    invested = {} if inv is None else {d: v for d, v in inv.select("d", "value").iter_rows()}
    for name, terms in rows.items():
        d, t = name[:-1].split(",")[-2:]
        cols = {c: v for c, v in terms.items() if c.startswith(f"v_invest_n[{node},")}
        assert bool(cols) == invest and all(v == pytest.approx(-0.3) for v in cols.values()), terms
        built = sum(invested.get(c[:-1].split(",")[-1], 0.0) for c in cols)
        assert _state_mwh(step, node)[t] == pytest.approx(0.3 * (_existing(fd, node, d) + built * su), rel=1e-7)


def _end_state_closed_form(step, in_service: list[str], existing: float, node: str = "battery") -> None:
    """The end row of ``step`` pins v_state[node, p2035, last] to 0.3·(existing + su·Σ v_invest_n[d]) over the
    invest periods ``in_service`` (battery_invest: lifetime_method default reinvest_automatic, so every investment
    stays in service to the end of the horizon; virtual_unitsize 1, so su = 1 MWh per unit).  ``existing`` comes
    from the fixture or the earlier solves, not from the row: the row must have exactly −0.3 on each in-service
    v_invest_n, 1 on the state (state units), and the bound 0.3·existing / su."""
    fd = step.flex_data
    rows = row_terms(build(fd), END, f"{node},")
    assert len(rows) == 1, rows
    (name, terms), = rows.items()
    _d, t = name[:-1].split(",")[-2:]
    assert name.startswith(f"{END}[{node},p2035,"), name
    su = _su(fd, node)
    assert su == pytest.approx(1.0)
    cols = {c: v for c, v in terms.items() if c.startswith(f"v_invest_n[{node},")}
    assert cols == {f"v_invest_n[{node},{d}]": pytest.approx(-0.3) for d in in_service}, cols
    lo, hi = row_bounds(build(fd), END, f"{node},")[name]
    assert terms[f"v_state[{node},p2035,{t}]"] == pytest.approx(1.0)
    assert lo == pytest.approx(hi) and lo == pytest.approx(0.3 * existing / su)
    inv = utf8(step.solution.value("v_invest_n")).filter(pl.col("n") == node)
    built = sum(v for d, v in inv.select("d", "value").iter_rows() if d in in_service)
    assert _state_mwh(step, node)[t] == pytest.approx(0.3 * (existing + built * su), rel=1e-7)


@pytest.mark.parametrize("invest_to", ["p2035", "p2030"])
def test_fix_end_in_every_solve_that_reaches_the_model_end(tmp_path_factory, invest_to):
    """Top-level sequence [invest_24h, dispatch_fullYear_roll] (no contains_solve), battery bind_forward_only + fix_end
    0.3 (owner decision Q-c15f-D: fix_end is about the last step of the entire model, t0072 of p2035).

    * ``p2035``: the invest solve covers p2020–p2035 with 24 h steps; its last step t0049 lasts 24 h, so it ends at
      t0072 of p2035 and holds the model's last step: its end row is v_state[battery,p2035,t0049] with −0.3 on the
      in-service v_invest_n columns, i.e. the state is 0.3·(existing + built) there: existing 50 MWh (tests.json
      battery) and, battery_invest being reinvest_automatic, the units built in all four invest periods p2020–p2035
      (su 1).  The last dispatch roll
      (t0049–t0072, 36 h / 24 h) holds it too and has its own end row (0.3 of its existing capacity).  Both pinned.
    * ``p2030``: the invest solve stops at the end of p2030 and never reaches p2035: no end row (before Q-c15f-D it
      was not pinned either, being followed by the dispatch at its level).  Only the last dispatch roll is pinned.

    Earlier dispatch rolls end before t0072 of p2035 and have no end row.  Before, the last-solve-of-the-level rule
    gave the invest solve of the ``p2035`` case no end row."""
    periods = ["p2020", "p2025", "p2030", "p2035"][: 4 if invest_to == "p2035" else 3]
    url, scen = make_db(tmp_path_factory, alt=f"sse_end_seq_{invest_to}", base_chain=INVEST_DISPATCH, values=[
        ["model", "flexTool", "solves", b64({"value_type": "str", "data": ["invest_24h", "dispatch_fullYear_roll"],
                                              "index_name": "sequence_index"}, "array")],
        ["solve", "invest_24h", "solve_mode", _s("single_solve")],
        ["solve", "invest_24h", "invest_periods", b64({"value_type": "str", "data": periods,
                                                        "index_name": "period"}, "array")],
        ["solve", "invest_24h", "realized_invest_periods", b64({"value_type": "str", "data": periods,
                                                                 "index_name": "period"}, "array")],
        ["solve", "invest_24h", "period_timeset", b64({"index_type": "str", "index_name": "period",
                                                        "data": [[p, "fullYear_24h"] for p in periods]}, "map")],
        ["solve", "invest_24h", "years_represented", b64({"index_type": "str", "index_name": "period",
                                                           "data": [[p, 5.0] for p in periods]}, "map")],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", _f(36.0)],
        ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", _f(24.0)],
        ["storage", "battery", "storage_start_end_method", _s("fix_end")],
        ["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
        ["storage", "battery", "storage_solve_horizon_method", _s("free")],
        ["storage", "battery", "storage_state_end", _f(0.3)]])
    steps = run(tmp_path_factory, url, scen)
    assert all(s.solution.optimal for s in steps.values())
    rolls = [k for k in steps if k.startswith("dispatch_fullYear_roll_roll_")]
    assert len(rolls) > 3 and set(steps) == {"invest_24h", *rolls}
    inv = steps["invest_24h"]
    assert {d for d, _t in _last_steps(inv.flex_data)} == {periods[-1]}
    inv_rows = set(row_terms(build(inv.flex_data), END, "battery,"))
    if invest_to == "p2035":
        assert inv.flex_data.storage_solve_at_model_end is True
        assert inv_rows == {f"{END}[battery,p2035,t0049]"}
        _end_row_holds(inv, invest=True)
        assert _existing(inv.flex_data, "battery", "p2035") == pytest.approx(50.0)
        _end_state_closed_form(inv, ["p2020", "p2025", "p2030", "p2035"], 50.0)
    else:
        assert inv.flex_data.storage_solve_at_model_end is False
        assert not inv_rows
    for name in rolls[:-1]:
        assert steps[name].flex_data.storage_solve_at_model_end is False, name
        assert not row_terms(build(steps[name].flex_data), END, "battery,"), name
    last = steps[rolls[-1]]
    assert last.flex_data.storage_solve_at_model_end is True
    assert set(row_terms(build(last.flex_data), END, "battery,")) == {f"{END}[battery,p2035,t0072]"}
    _end_row_holds(last)
    assert _realised_end(last) == pytest.approx(0.3 * _existing(last.flex_data, "battery", "p2035"), abs=1e-6)


def _steps(names: list[str], hours: float) -> list:
    from types import SimpleNamespace
    return [SimpleNamespace(timestep=n, index=i, duration=str(hours)) for i, n in enumerate(names)]


def test_reaches_model_end_unit():
    """Which sub-solves hold the model's last step (base timeline t01–t12 in p1 and p2): every sub-solve whose last
    step ends at t12 of p2, whatever its nesting level or position in the run.

    * ``inv`` (6 h aggregated steps t01, t07 over p1 + p2): t07 lasts 6 h and ends at t12 → reaches.
    * ``r0`` (p2 t01–t08) ends at t08; ``r1`` (p2 t05–t12) reaches; its realised-dispatch sibling ``rd1`` (same
      steps) reaches; ``r0``'s sibling ``rd0`` does not.
    * ``early`` (p1 only) and ``short`` (6 h steps t01 only in p2: ends at t06) do not reach.
    * ``sto`` (stochastic: trunk p2 t01–t06, branches p2_hi / p2_lo t07–t12) reaches through its branches.
    * ``lost`` (a timeset with no timeline) cannot be placed: does not reach."""
    from flextool.engine.solve._carry_routing import reaches_model_end

    hourly = [f"t{i:02d}" for i in range(1, 13)]
    six = _steps(["t01", "t07"], 6)
    atl = {"inv": {"p1": six, "p2": six}, "early": {"p1": _steps(hourly, 1)},
           "r0": {"p2": _steps(hourly[:8], 1)}, "rd0": {"p2": _steps(hourly[:8], 1)},
           "r1": {"p2": _steps(hourly[4:], 1)}, "rd1": {"p2": _steps(hourly[4:], 1)},
           "short": {"p2": six[:1]},
           "sto": {"p2": _steps(hourly[:6], 1), "p2_hi": _steps(hourly[6:], 1), "p2_lo": _steps(hourly[6:], 1)},
           "lost": {"p2": _steps(hourly, 1)}}
    solves = list(atl)
    complete = {s: s for s in solves} | {"r0": "r", "rd0": "r", "r1": "r", "rd1": "r"}
    used = {"inv": [("p1", "ts6"), ("p2", "ts6")], "early": [("p1", "ts1")], "r": [("p2", "ts1")],
            "short": [("p2", "ts6")], "sto": [("p2", "ts1"), ("p2_hi", "ts1"), ("p2_lo", "ts1")],
            "lost": [("p2", "nowhere")]}
    got = dict(zip(solves, reaches_model_end(
        solves, atl, {"sto": [("p2", "p2"), ("p2", "p2_hi"), ("p2", "p2_lo")]},
        complete_solve=complete, timesets_used_by_solves=used,
        timesets__timeline={"ts1": "tl", "ts6": "tl6"},
        timelines={"tl": [(n, 1.0) for n in hourly], "tl6": [("t01", 6.0), ("t07", 6.0)]},
        original_timeline={"tl6": "tl"}, siblings={"rd0": "r0", "rd1": "r1"})))
    assert got == {"inv": True, "early": False, "r0": False, "rd0": False, "r1": True, "rd1": True,
                   "short": False, "sto": True, "lost": False}
    # No sub-solve can be placed: the run's last sub-solve and its sibling reach the end.
    got = reaches_model_end(["a", "b", "rb"], {"a": {}, "b": {}, "rb": {}}, {}, complete_solve={},
                            timesets_used_by_solves={}, timesets__timeline={}, timelines={}, original_timeline={},
                            siblings={"rb": "b"})
    assert got == [False, True, True]


# ---------------------------------------------------------------------------
# fix_start_end ignores the storage_binding_method (N12)
# ---------------------------------------------------------------------------

FIVE_WEEKS = ["init", "west", "wind", "battery", "5weeks"]


def _n12_state(method: str, d: str, t: str) -> float:
    """The forward chain of the N12 fixture (MWh): 10 at the start, 20 from t0003 of p2020, 30 from t0003 of p2025.
    A block node's state is the state at the end of its block (t0001–t0004, t0009–t0016, t0025–t0028,
    t0037–t0040), so 20 in every p2020 block and 30 in every p2025 block."""
    if d == "p2020":
        return 20.0 if method == "bind_intraperiod_blocks" or t >= "t0003" else 10.0
    return 30.0 if method == "bind_intraperiod_blocks" or t >= "t0003" else 20.0


@pytest.mark.parametrize("method", ["bind_within_solve", "bind_within_timeblock", "bind_within_period",
                                    "bind_within_period_blended_weights", "bind_intraperiod_blocks"])
def test_fix_start_end_cyclic_chains_forward(tmp_path_factory, method):
    """y2020_5week (p2020, p2025; steps t0001–t0004, t0009–t0016, t0025–t0028, t0037–t0040 in each), battery
    fix_start_end with storage_state_start 0.25 and storage_state_end 0.5, existing 40 MWh in p2020 and 60 MWh in
    p2025, no self-discharge, inverter capacity 0 (no flows), inflow +10 MWh at t0003 of each period.  With
    fix_start_end the binding method is ignored (reference/storages.md), so the chain runs forward through both periods: it
    starts from 0.25·40 = 10 MWh, holds 10 + 10 = 20 from t0003 of p2020, continues into p2025 at 20, holds
    20 + 10 = 30 from its t0003 and ends at 30 = 0.5·60 MWh, the end pin, with no slack (_n12_state).  Both periods
    end at t0040, but only the solve's last period is last (#37): p2020's end (20 MWh) is not pinned.  A
    bind_intraperiod_blocks node keeps its blocks.  The
    blended method has no representative periods here: blended → plain (downgrade) → forward-only.  Before, each
    cycle needed a net inflow of 0 (each period has +10: slack), and with bind_within_solve the start and end pins
    sat on one state."""
    from flextool.engine.model import _self_discharge

    url, scen = make_db(tmp_path_factory, alt=f"sse_n12_{method[5:]}", base_chain=FIVE_WEEKS, values=[
        ["storage", "battery", "storage_binding_method", _s(method)],
        ["storage", "battery", "storage_start_end_method", _s("fix_start_end")],
        ["storage", "battery", "storage_state_start", _f(0.25)],
        ["storage", "battery", "storage_state_end", _f(0.5)], NO_LOSS,
        # 40 MWh in p2020 and 60 MWh in p2025: units of 60 MWh, 40 / 60 and 1 of them.
        ["storage", "battery", "unit_size_energy", _f(60.0)],
        ["storage", "battery", "number_of_existing_storages",
         b64({"index_type": "str", "index_name": "period", "data": [["p2020", 40.0 / 60.0], ["p2025", 1.0]]},
             "map")],
        ["node", "battery", "inflow", time_map({"t0003": 10.0}, 0.0)],
        ["connection", "battery_inverter", "existing", _f(0.0)]])
    step = list(run(tmp_path_factory, url, scen).values())[-1]
    assert step.solution.optimal
    fd = step.flex_data
    existing = {d: _existing(fd, "battery", d) for d in ("p2020", "p2025")}
    assert existing == {"p2020": pytest.approx(40.0), "p2025": pytest.approx(60.0)}
    for cyclic in ("storage_bind_within_solve", "storage_bind_within_timeblock", "storage_bind_within_period",
                   "storage_bind_within_period_blended_weights"):
        frame = getattr(fd, cyclic)
        assert frame is None or "battery" not in utf8(frame)["n"].to_list(), cyclic
    if method == "bind_intraperiod_blocks":
        assert "battery" in utf8(fd.nodeStateBlock)["n"].to_list()
        assert utf8(_self_discharge.block_forward_nodes(fd))["n"].to_list() == ["battery"]
        assert _self_discharge.block_cyclic_nodes(fd) is None
    else:
        assert "battery" in utf8(fd.storage_bind_forward_only)["n"].to_list()
    pb = build(fd)
    assert not row_terms(pb, PIN, "battery,") and not _bare(pb, "battery")
    su = _su(fd)
    last = _last_steps(fd)
    assert last == {("p2025", "t0040")}
    ends = row_bounds(pb, END, "battery,")
    assert set(ends) == {f"{END}[battery,{d},{t}]" for d, t in last}
    for d, t in last:
        lo, hi = ends[f"{END}[battery,{d},{t}]"]
        assert lo == pytest.approx(0.5 * existing[d] / su) and hi == pytest.approx(lo)
    rows = utf8(step.solution.value("v_state")).filter(pl.col("n") == "battery")
    assert rows.height == 40
    for d, t, v in rows.select("d", "t", "value").iter_rows():
        assert v * su == pytest.approx(_n12_state(method, d, t), abs=1e-6), (d, t, v * su)
    for slack in ("vq_state_up", "vq_state_down"):
        hit = utf8(step.solution.value(slack)).filter(pl.col("n") == "battery")
        assert hit.height == 0 or hit["value"].abs().max() == pytest.approx(0.0, abs=1e-9), slack


@pytest.mark.parametrize("method", ["use_reference_value", "use_reference_price", "fix_end"])
def test_only_the_solves_last_period_ends_the_horizon(tmp_path_factory, method):
    """y2020_5week holds p2020 and p2025, both ending at t0040 (one shared timeset).  Only the solve's last period
    ends the horizon (#37, owner Q17): with battery bind_forward_only (existing 50 MWh, no self-discharge) the
    reference value 0.4 pins only the end of p2025 (0.4·50 = 20 MWh), the reference price 30 values only that state
    (a negative objective coefficient; none on the end of p2020), and fix_end 0.3 pins only that state (0.3·50 =
    15 MWh).  The end of p2020 continues into p2025 (forward chain) and is free.  Before, period_last held both
    periods, so the end of p2020 was pinned / valued too, mid-horizon."""
    values = {"use_reference_value": [], "use_reference_price": [
        ["storage", "battery", "storage_solve_horizon_method", _s("use_reference_price")]], "fix_end": [
        ["storage", "battery", "storage_solve_horizon_method", _s("free")],
        ["storage", "battery", "storage_start_end_method", _s("fix_end")]]}[method]
    url, scen = make_db(tmp_path_factory, alt=f"sse_37_{method}", base_chain=FIVE_WEEKS, values=[
        ["storage", "battery", "storage_binding_method", _s("bind_forward_only")], NO_LOSS] + values)
    step = list(run(tmp_path_factory, url, scen).values())[-1]
    assert step.solution.optimal
    fd = step.flex_data
    assert {(d, t) for d, t in utf8(fd.nodeState_last_dt).filter(pl.col("n") == "battery")
            .select("d", "t").iter_rows()} == {("p2020", "t0040"), ("p2025", "t0040")}
    assert utf8(fd.period_last)["d"].to_list() == ["p2025"]
    pb = build(fd)
    family = {"use_reference_value": REF, "fix_end": END}.get(method)
    for fam in (REF, END):
        want = {f"{fam}[battery,p2025,t0040]"} if fam == family else set()
        assert set(row_terms(pb, fam, "battery,")) == want, fam
    if family is not None:
        share = 0.4 if method == "use_reference_value" else 0.3
        end = utf8(step.solution.value("v_state")).filter(
            (pl.col("n") == "battery") & (pl.col("d") == "p2025") & (pl.col("t") == "t0040"))
        assert float(end["value"][0]) * _su(fd) == pytest.approx(share * 50.0, abs=1e-6)
    else:
        m = pb.canonicalise()
        obj = {nm: float(m.col_obj[i]) for i, nm in enumerate(m.col_names) if nm.startswith("v_state[battery,")}
        assert obj["v_state[battery,p2025,t0040]"] < 0.0
        assert {nm for nm, c in obj.items() if c != 0.0} == {"v_state[battery,p2025,t0040]"}


def test_period_last_is_the_last_period_and_its_branches():
    """``_compute_first_and_last_periods``: periods sharing a timeset are not all last — only the solve's last period
    (#37); in a stochastic solve the last period's branch siblings that end on the same step are last with it (the
    anchor group of the last period, as listed in period__branch), an earlier anchor's group is not."""
    from types import SimpleNamespace

    from flextool.engine.preprocess.emit._solve_writers import _compute_first_and_last_periods

    def atl(spec: dict) -> dict:
        return {p: [SimpleNamespace(timestep=a), SimpleNamespace(timestep=b)] for p, (a, b) in spec.items()}

    shared = atl({"p2020": ("t0001", "t0040"), "p2025": ("t0001", "t0040"), "p2030": ("t0001", "t0040")})
    assert _compute_first_and_last_periods(shared, [("p2020", "ts")], [])[0] == ["p2030"]
    stoch = atl({"p2035": ("t0001", "t0003"), "p2035_high": ("t0001", "t0003"), "p2040": ("t0004", "t0006"),
                 "p2040_high": ("t0004", "t0006"), "p2040_low": ("t0004", "t0006")})
    branches = [("p2035", "p2035"), ("p2035", "p2035_high"), ("p2040", "p2040"), ("p2040", "p2040_high"),
                ("p2040", "p2040_low")]
    assert _compute_first_and_last_periods(stoch, [("p2035", "ts")], branches)[0] == [
        "p2040_low", "p2040", "p2040_high"]
    trunk = atl({"period1": ("t0001", "t0048"), "period1_upper": ("t0001", "t0048"),
                 "period1_lower": ("t0001", "t0048")})
    tb = [("period1", "period1"), ("period1", "period1_realized"), ("period1", "period1_upper"),
          ("period1", "period1_lower")]
    assert _compute_first_and_last_periods(trunk, [("period1", "ts")], tb)[0] == [
        "period1_lower", "period1", "period1_upper"]


def test_fix_start_end_blocks_continue_between_solves(tmp_path_factory):
    """The manual 4-solve sequence (y2020 → y2035, one period each), battery bind_intraperiod_blocks + fix_start_end
    (start 0.1, end 0.3), no self-discharge, no inflow on the battery.  The blocks chain forward, so the node is not
    cyclic: each later solve continues from the state its predecessor realised (the first block's balance holds
    −carry, as a forward-only node's first step), and no solve has the wrap-target pin.  The end pin sits at the
    model's last step (p2035 t0040) in every solve whose horizon holds it: y2030 (p2030 + p2035) and y2035 (p2035),
    not y2020 (ends with p2025) nor y2025 (p2030).  Before, the blocks looped in each solve: no carry in the balance
    (bound 0).

    The pinned value (storage_state_end 0.3): the state at p2035 t0040 = 0.3·(existing + built), with existing the
    tests.json 50 MWh plus what y2020 and y2025 built in their realised periods p2020 / p2025 (reinvest_automatic:
    in service to the end of the horizon; su 1), and built the solve's own investments in service at p2035 —
    y2030: v_invest_n[p2030] and [p2035], y2035: v_invest_n[p2035]."""
    url, scen = make_db(tmp_path_factory, alt="sse_n12_seq_blocks", base_chain=SEQ, values=[
        ["storage", "battery", "storage_binding_method", _s("bind_intraperiod_blocks")],
        ["storage", "battery", "storage_start_end_method", _s("fix_start_end")], NO_LOSS])
    steps = list(run(tmp_path_factory, url, scen).values())
    assert [s.solve_name for s in steps] == ["y2020_5week", "y2025_5week", "y2030_5week", "y2035_5week"]
    assert all(s.solution.optimal for s in steps)
    assert _carry(steps[0].flex_data) is None
    for i, step in enumerate(steps):
        fd = step.flex_data
        pb = build(fd)
        assert not row_terms(pb, PIN, "battery,"), step.solve_name
        assert set(row_terms(pb, END, "battery,")) == (
            {f"{END}[battery,p2035,t0040]"} if i >= 2 else set()), step.solve_name
        if i >= 2:
            earlier = sum(v for prev, d0 in ((steps[0], "p2020"), (steps[1], "p2025"))
                          for d, v in utf8(prev.solution.value("v_invest_n")).filter(pl.col("n") == "battery")
                          .select("d", "value").iter_rows() if d == d0)
            existing = 50.0 + earlier * _su(steps[0].flex_data)
            assert _existing(fd, "battery", "p2035") == pytest.approx(existing, rel=1e-9), step.solve_name
            _end_state_closed_form(step, ["p2030", "p2035"] if i == 2 else ["p2035"], existing)
        if i == 0:
            continue
        want = _realised_end(steps[i - 1])
        assert _carry(fd) == pytest.approx(want, abs=1e-9)
        d, t = utf8(fd.nodeState_first_dt).filter(pl.col("n") == "battery").select("d", "t").row(0)
        name = f"nodeBalanceBlock_eq[battery,{d},{t}]"
        lo, hi = row_bounds(pb, "nodeBalanceBlock_eq", f"battery,{d},{t}")[name]
        assert lo == pytest.approx(-want, abs=1e-9) and hi == pytest.approx(lo), step.solve_name


class _Provider:
    def __init__(self, frames: dict):
        self.frames = dict(frames)

    def has(self, key: str) -> bool:
        return key in self.frames

    def get(self, key: str):
        return self.frames[key]

    def put(self, key: str, frame) -> None:
        self.frames[key] = frame


def test_fix_start_end_mapping_rewrites_only_fix_start_end_nodes():
    """The per-solve mapping: a fix_start_end node's cyclic method becomes its forward-only equivalent (blended →
    forward-only blended); bind_forward_only, bind_intraperiod_blocks (the model chains its blocks forward) and the
    nodes of the other start / end methods keep their method."""

    from flextool.engine.solve._run_model._rp_methods import _fix_start_end_chains_forward

    methods = {"a": "bind_within_solve", "b": "bind_within_timeblock", "c": "bind_within_period",
               "d": "bind_within_solve_blended_weights", "e": "bind_within_period_blended_weights",
               "f": "bind_forward_only", "g": "bind_intraperiod_blocks", "h": "bind_within_solve",
               "i": "bind_within_solve"}
    start_end = {n: "fix_start_end" for n in "abcdefg"} | {"h": "fix_start", "i": "fix_end"}
    provider = _Provider({
        "input/node__storage_binding_method": pl.DataFrame({"node": list(methods),
                                                            "storage_binding_method": list(methods.values())}),
        "input/node__storage_start_end_method": pl.DataFrame({"node": list(start_end),
                                                              "storage_start_end_method": list(start_end.values())})})
    _fix_start_end_chains_forward(solve="s", provider=provider)
    got = dict(provider.get("input/node__storage_binding_method").iter_rows())
    assert got == {"a": "bind_forward_only", "b": "bind_forward_only", "c": "bind_forward_only",
                   "d": "bind_forward_only_blended_weights", "e": "bind_forward_only_blended_weights",
                   "f": "bind_forward_only", "g": "bind_intraperiod_blocks", "h": "bind_within_solve",
                   "i": "bind_within_solve"}


def test_fix_start_end_note_is_shown_once_per_solve(caplog):
    """The rolls of one solve share the binding-method frame: note W-0710 names the mapped node and the
    bind_intraperiod_blocks node (whose method stays) in one line for the complete solve, not once per roll; another
    solve gets its own line.  The note shows (INFO), unlike the runner logger, which the cascade pins at ERROR."""
    import logging

    from flextool import run_warnings
    from flextool.engine.solve._run_model._rp_methods import _fix_start_end_chains_forward

    provider = _Provider({
        "input/node__storage_binding_method": pl.DataFrame({"node": ["a", "g"], "storage_binding_method": [
            "bind_within_solve", "bind_intraperiod_blocks"]}),
        "input/node__storage_start_end_method": pl.DataFrame({"node": ["a", "g"], "storage_start_end_method": [
            "fix_start_end", "fix_start_end"]})})
    run_warnings.start_run()
    try:
        with caplog.at_level(logging.INFO, logger=run_warnings.LOGGER_NAME):
            for k in range(3):
                _fix_start_end_chains_forward(solve=f"d_roll_{k}", provider=provider, complete_solve_name=f"d_roll_{k}")
            _fix_start_end_chains_forward(solve="other", provider=provider, complete_solve_name="other")
        lines = [r.getMessage() for r in caplog.records
                 if r.name == run_warnings.LOGGER_NAME and r.levelno == logging.INFO]
    finally:
        run_warnings.start_run()
    assert lines == [
        "Note: storage_binding_method not used with fix_start_end in 'd' (2 cases, e.g. 'a') [W-0710]",
        "Note: storage_binding_method not used with fix_start_end in 'other' ('g') [W-0710]",
    ], lines


# ---------------------------------------------------------------------------
# A LP rebuilt after the solve is the LP that was solved (item 149)
# ---------------------------------------------------------------------------


def _run_keeping_workdir(tmp_path_factory, url: str, scen: str) -> tuple[list, Path, Path]:
    """Run the chain in a ``work_<scenario>`` folder and return ``(steps, work_folder, load_folder)``; ``load_folder``
    is an empty sibling folder for the rebuild (an empty folder has no ``tests.sqlite`` and no CSV for the loader's
    disk fallbacks, as production's work folder)."""
    from flextool.engine import run_chain_from_db

    root = tmp_path_factory.mktemp(f"{scen}_root")
    wf = root / f"work_{scen}"
    wf.mkdir()
    load_folder = root / f"load_{scen}"
    load_folder.mkdir()
    steps = list(run_chain_from_db(url, scen, work_folder=wf, keep_solutions=True).values())
    return steps, wf, load_folder


@pytest.mark.parametrize("chain", ["single", "sequence"])
def test_rebuild_from_the_post_solve_provider_is_the_solved_lp(tmp_path_factory, chain):
    """After a solve the Provider keeps the carriers the solve consumed (``handoff/*``) and exposes its own end state
    beside them (``produced_handoff/*``).
    ``load_flextool(<empty folder>, provider=<post-solve provider>, db_reader=…)`` (no ``handoff=``) then rebuilds the
    last solve's LP: the same carry (none in a single solve, which starts from fix_start 0.1·50 = 5 MWh; the previous
    solve's realised end in the 4-solve sequence) and the same optimum; the csv dump holds the same carry in
    ``handoff/roll_end_state.csv`` and the solve's own end in ``produced_handoff/roll_end_state.csv``.  Before, the
    post-solve provider held the solve's own realised end as ``handoff/roll_end_state``, so the rebuild started from
    it (single: no fix_start, carry = its own end)."""
    values = [["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
              ["storage", "battery", "storage_solve_horizon_method", _s("free")], NO_LOSS]
    url, scen = make_db(tmp_path_factory, alt=f"sse_rebuild_{chain}",
                        base_chain=SEQ if chain == "sequence" else WIND_BATTERY, values=values)
    steps, wf, load_folder = _run_keeping_workdir(tmp_path_factory, url, scen)
    last = steps[-1]
    want_carry = _realised_end(steps[-2]) if chain == "sequence" else None
    own_end = _realised_end(last)
    assert want_carry is None or abs(want_carry - own_end) > 1.0, "the test needs a carry that differs from the end"

    def _as_carry(value: "float | None"):
        return pytest.approx(value, abs=1e-9) if value is not None else None

    assert _carry(last.flex_data) == _as_carry(want_carry)

    from polar_high import Problem

    from flextool.engine import build_flextool, load_flextool
    from flextool.engine.input._spinedb_reader import SpineDbReader
    from tests._support.load import clone_provider

    # The production loader call minus ``handoff=``: the post-solve provider alone must carry the consumed carry.
    # A clone and an empty load folder, so the load cannot build axis Enums onto the step's provider.
    provider = last.flex_data_provider
    assert not any(load_folder.iterdir())
    rebuilt = load_flextool(load_folder, provider=clone_provider(provider), db_reader=SpineDbReader(url, scenario=scen))
    assert provider.axis_enums is None
    assert _carry(rebuilt) == _as_carry(want_carry)
    pb = Problem()
    build_flextool(pb, rebuilt)
    sol = pb.solve()
    assert sol.optimal
    assert sol.obj == pytest.approx(last.solution.obj, rel=1e-9)

    provider.snapshot_processed_inputs(wf)
    for folder, want in (("handoff", want_carry), ("produced_handoff", own_end)):
        dumped = pl.read_csv(wf / folder / "roll_end_state.csv").filter(pl.col("node") == "battery")
        got = float(dumped["value"][0]) if dumped.height else None
        assert got == _as_carry(want), folder
    produced = utf8(provider.get(K.produced_handoff_key(K.HANDOFF_ROLL_END_STATE))).filter(pl.col("node") == "battery")
    assert float(produced["value"][0]) == pytest.approx(own_end, abs=1e-9)


# ---------------------------------------------------------------------------
# A forecast's first step: one start (or carry) term and no self-wrap
# ---------------------------------------------------------------------------
# fwd_fix terms:  − v_state[n,d,t]·su + state_start·existing   ∀ (n,d,t) ∈ nodeState_first_dt (no loss here)
# roll-continue:  − v_state[n,d,t]·su + roll_continue_state
# so the first-step row of a bind_forward_only + fix_start node holds one v_state column (its own step) and the
# start (or carry) energy in its RHS: −(start energy + inflow of the step).  A forecast that branches mid-horizon
# lags to the pre-reveal history instead (no start term).
#
# stochastics.json (alternative system): hydro_reservoir node_type storage, existing 5000 (virtual_unitsize unset =
# 1 MWh, so 5000 MWh), storage_start_end_method fix_start, storage_state_start 0.5 (2500 MWh), inflow 400 MW;
# storage_binding_method unset = bind_forward_only; no self_discharge_loss; timeline y2020 steps of 1 h.
# 2_day_stochastic_dispatch fans out at period1 / t0001 (the solve's first step) into realized / upper / lower /
# mid; 1_week_rolling_wind fans out in every roll (horizon 96 h, jump 24 h).

STOCH_JSON = REPO / "tests" / "fixtures" / "stochastics.json"
MIDHORIZON_JSON = REPO / "tests" / "fixtures" / "stoch_two_period_midhorizon_nreal0.json"
HYDRO = "hydro_reservoir"
HYDRO_EXISTING = 5000.0
HYDRO_INFLOW = 400.0


def _overlay_steps(tmp_path_factory, fixture: Path, base: str, alt: str, values: list,
                   entities: list = ()) -> list:
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db
    from tests.engine.test_cyclic_fix_start import _lp_snapshot

    data = _lp_snapshot()._overlay(json.loads(fixture.read_text(encoding="utf-8")), name=alt, base=base, values=values,
                                   entities=list(entities))
    work = tmp_path_factory.mktemp(alt)
    (work / "f.json").write_text(json.dumps(data))
    url = json_to_db(work / "f.json", work / "f.sqlite")
    migrate_database(url)
    steps = list(run_chain_from_db(url, alt, work_folder=work / "w", keep_solutions=True).values())
    assert steps and all(s.solution.optimal for s in steps)
    return steps


def _state_terms(pb, family: str, node: str) -> dict[str, tuple[dict[str, float], tuple[float, float]]]:
    """``{row: ({v_state column: non-zero coefficient}, (lower, upper))}`` of ``family[node,…]``."""
    terms = {k: v for k, v in row_terms(pb, family, f"{node},").items() if k.startswith(f"{family}[")}
    bounds = row_bounds(pb, family, f"{node},")
    return {k: ({c: x for c, x in cols.items() if c.startswith("v_state[") and x != 0.0}, bounds[k])
            for k, cols in terms.items()}


def _the_fan(steps: list):
    """The 2day_dispatch solve (the fan) of a 2_day_stochastic_dispatch run."""
    (step,) = [s for s in steps if s.solve_name == "2day_dispatch"]
    return step


def _first_steps(fd, node: str) -> list[tuple[str, str]]:
    return utf8(fd.nodeState_first_dt).filter(pl.col("n") == node).sort("d", "t").select("d", "t").rows()


def test_forecast_first_step_takes_the_start_once(tmp_path_factory):
    """2_day_stochastic_dispatch (fan at the solve's first step): each forecast's first-step row has its own state
    column only (−su) and RHS −(0.5·5000 + 400·1 h) = −2900.  Before, the row also wrapped to the forecast's last
    step (+su·S[d,t0048]): a self-wrap on top of the start."""
    step = _the_fan(_overlay_steps(tmp_path_factory, STOCH_JSON, "2_day_stochastic_dispatch", "fsf_fan", []))
    fd = step.flex_data
    first = _first_steps(fd, HYDRO)
    assert [d for d, _t in first] == ["period1_lower", "period1_mid", "period1_realized", "period1_upper"]
    su = _su(fd, HYDRO)
    rows = _state_terms(build(fd), "nodeBalance_eq", HYDRO)
    rhs = -(0.5 * HYDRO_EXISTING + HYDRO_INFLOW * 1.0)
    for d, t in first:
        assert t == "t0001"
        cols, (lo, hi) = rows[f"nodeBalance_eq[{HYDRO},{d},{t}]"]
        assert cols == {f"v_state[{HYDRO},{d},{t}]": pytest.approx(-su)}, d
        assert lo == pytest.approx(rhs) and hi == pytest.approx(rhs), d


def test_forecast_first_step_within_solve_keeps_its_own_wrap(tmp_path_factory):
    """bind_within_solve twin: each forecast wraps to its own last step (t0048 of the 48 h 2day timeset), never to
    another forecast's, and the row has no start term (the cyclic node's fix_start is the pin row): RHS −400."""
    step = _the_fan(_overlay_steps(tmp_path_factory, STOCH_JSON, "2_day_stochastic_dispatch", "fsf_fan_ws",
                                   [["storage", HYDRO, "storage_binding_method", "bind_within_solve"]]))
    fd = step.flex_data
    first = _first_steps(fd, HYDRO)
    assert len(first) == 4
    su = _su(fd, HYDRO)
    rows = _state_terms(build(fd), "nodeBalance_eq", HYDRO)
    for d, t in first:
        cols, (lo, hi) = rows[f"nodeBalance_eq[{HYDRO},{d},{t}]"]
        assert cols == {f"v_state[{HYDRO},{d},{t}]": pytest.approx(-su),
                        f"v_state[{HYDRO},{d},t0048]": pytest.approx(su)}, d
        assert lo == pytest.approx(-HYDRO_INFLOW) and hi == pytest.approx(-HYDRO_INFLOW), d


def test_midhorizon_forecast_first_step_continues_from_the_history(tmp_path_factory):
    """stoch_two_period_midhorizon_nreal0.json ``midhorizon`` (p2035 = t0001-t0003 before the reveal, p2040 fans
    out into high / low at t0004) plus a storage node ``store`` (existing 20, virtual_unitsize 1 = 20 MWh,
    bind_forward_only + fix_start 0.5, no inflow) linked to elec.  The solve's first step p2035/t0001 takes the
    start: −su·S, RHS −0.5·20 = −10.  Each p2040 forecast's first step lags to the last pre-reveal step
    (+su·S[p2035,t0003]) and has no start term (RHS 0) and no self-wrap."""
    s_ents, s_vals = storage_rows("store", unit_size_energy=1.0, number_of_existing_storages=20.0,
                                  storage_binding_method="bind_forward_only", storage_start_end_method="fix_start",
                                  storage_state_start=0.5)
    ents = [["node", "store"], *s_ents, ["connection", "store_conn"],
            ["connection__node__node", ["store_conn", "elec", "store"]]]
    vals = [*s_vals, ["node", "store", "penalty_up", 10000.0], ["node", "store", "penalty_down", 10000.0],
            ["connection", "store_conn", "existing", 50.0], ["connection", "store_conn", "efficiency", 0.9]]
    (step,) = _overlay_steps(tmp_path_factory, MIDHORIZON_JSON, "midhorizon", "fsf_mid", vals, ents)
    fd = step.flex_data
    assert _first_steps(fd, "store") == [("p2035", "t0001")]
    su = _su(fd, "store")
    rows = _state_terms(build(fd), "nodeBalance_eq", "store")
    cols, (lo, hi) = rows["nodeBalance_eq[store,p2035,t0001]"]
    assert cols == {"v_state[store,p2035,t0001]": pytest.approx(-su)}
    assert lo == pytest.approx(-0.5 * 20.0) and hi == pytest.approx(lo)
    for b in ("high", "low"):
        cols, (lo, hi) = rows[f"nodeBalance_eq[store,p2040_{b},t0004]"]
        assert cols == {"v_state[store,p2035,t0003]": pytest.approx(su),
                        f"v_state[store,p2040_{b},t0004]": pytest.approx(-su)}, b
        assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0, abs=1e-12), b


def _assert_one_start_or_carry(step, family: str, start: float, hours) -> int:
    """Every forecast's start row in ``family`` holds one non-zero state column of its own period (−su) and RHS
    −(start energy + inflow·hours(d)): roll 0 starts from fix_start (start·existing), later rolls from the carry."""
    fd = step.flex_data
    su = _su(fd, HYDRO)
    carry = _carry(fd, HYDRO)
    energy = start * HYDRO_EXISTING if carry is None else carry
    rows = _state_terms(build(fd), family, HYDRO)
    first = _first_steps(fd, HYDRO)
    assert first
    for d, t in first:
        cols, (lo, hi) = rows[f"{family}[{HYDRO},{d},{t}]"]
        assert list(cols.values()) == [pytest.approx(-su)], (step.solve_name, d, cols)
        assert next(iter(cols)).startswith(f"v_state[{HYDRO},{d},"), (step.solve_name, d, cols)
        rhs = -(energy + HYDRO_INFLOW * hours(fd, d))
        assert lo == pytest.approx(rhs) and hi == pytest.approx(rhs), (step.solve_name, d)
    return len(first)


def test_rolling_forecast_first_step_takes_the_start_or_the_carry_once(tmp_path_factory):
    """1_week_rolling_wind with storage_state_start 0.3: since 4.7.0 each roll realizes its jump under ``period1``
    and the forecasts continue from its last step, so each roll has one start row, at ``period1``'s first step: roll
    0 from 0.3·5000 = 1500 MWh (RHS −(1500 + 400) = −1900), each later roll from the realized carry (RHS
    −(carry + 400)); one state column per row (before: one row per forecast)."""
    steps = _overlay_steps(tmp_path_factory, STOCH_JSON, "1_week_rolling_wind", "fsf_roll",
                           [["storage", HYDRO, "storage_state_start", 0.3]])
    assert [s.solve_name for s in steps] == [f"1week_rolling_roll_{k}" for k in range(7)]
    assert _carry(steps[0].flex_data, HYDRO) is None
    assert all(_carry(s.flex_data, HYDRO) is not None for s in steps[1:])
    assert all(_first_steps(s.flex_data, HYDRO) == [("period1", f"t{24 * k + 1:04d}")] for k, s in enumerate(steps))
    fan_rows = [_assert_one_start_or_carry(s, "nodeBalance_eq", 0.3, lambda _fd, _d: 1.0) for s in steps]
    assert fan_rows == [1] * 7


def test_rolling_blocks_forecast_takes_the_start_or_the_carry_once(tmp_path_factory):
    """Same with bind_intraperiod_blocks: the roll holds the 168 h 1week timeblock in part, so its blocks chain
    forward: the jump's block (``period1``, 24 h) has the one start row, with one non-zero state column (−su; the
    block's state is one value) and RHS −(start energy + 400 · the block's hours): roll 0 −(1500 + 400·24) =
    −11 100; each forecast's block (72 h in roll 0) continues from it."""
    steps = _overlay_steps(tmp_path_factory, STOCH_JSON, "1_week_rolling_wind", "fsf_roll_blocks",
                           [["storage", HYDRO, "storage_binding_method", "bind_intraperiod_blocks"],
                            ["storage", HYDRO, "storage_state_start", 0.3]])

    def hours(fd, d):
        return float(utf8(fd.dt).filter(pl.col("d") == d).height)       # 1 h steps

    assert hours(steps[0].flex_data, "period1") == 24.0
    assert hours(steps[0].flex_data, "period1_mid") == 72.0
    for s in steps:
        assert _assert_one_start_or_carry(s, "nodeBalanceBlock_eq", 0.3, hours) == 1


def test_sequence_free_start_returns_at_the_model_end(tmp_path_factory):
    """A 4-solve sequence, battery bind_forward_only with a free start (fix_nothing): the last solve continues from a
    carry and reaches the end of the model, so it ends the battery at least at the level the first solve started it
    from (storage_state_roll_match, capped at the capacity; the matching end over a sequence, logic doc §4.1).  y2025
    does not reach the end of the model and keeps its horizon method (a carried start is not a decision)."""
    values = [["storage", "battery", "storage_binding_method", _s("bind_forward_only")],
              ["storage", "battery", "storage_start_end_method", _s("fix_nothing")],
              ["storage", "battery", "storage_solve_horizon_method", _s("free")], NO_LOSS]
    steps = list(_shared(tmp_path_factory, alt="sse_seq_match", base_chain=SEQ, values=values).values())
    start = float(utf8(steps[0].handoff.cycle_start_state).filter(pl.col("node") == "battery")["value"][0])
    assert not row_terms(build(steps[1].flex_data), "storage_state_roll_match", "battery,")
    rows = row_bounds(build(steps[-1].flex_data), "storage_state_roll_match", "battery,")
    assert rows and all(lo == pytest.approx(start) and hi == float("inf") for lo, hi in rows.values())
