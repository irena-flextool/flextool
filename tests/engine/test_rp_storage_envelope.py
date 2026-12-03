"""Blended-weight storage: each representative block's path is bounded through the chain level (item 1059).

With a ``*_blended_weights`` storage the level at step t of base period b is the chain level at the end of b plus the
weighted deviation of its blocks from their own ends: ``v_state_inter[b] + Σ_r w[b,r]·(v_state[r,t] − v_state[r,last])``.
The model bounds it with each block's highest and lowest level (``v_state_rp_max`` / ``v_state_rp_min``, per window
of a block): ``rp_inter_period_max_state`` / ``rp_inter_period_min_state``.  Before, a block's path was bounded by
the capacity alone, so a block could start full while the chain level of the base period it stands for was low.

Tiny models from the schema JSON (never a checked-in sqlite), 1 h steps, no losses, slacks at 10000 per MWh.

Case 1 — two consecutive weight-1 blocks (t0001-t0002 and t0003-t0004, each the representative of its own base
period), ``bind_within_solve_blended_weights``, a 10 MWh storage with inflow +10, −10, −10, +10.  Chronologically the
cumulative inflow runs 10, 0, −10, 0: a range of 20 MWh in a 10 MWh store, so 10 MWh must come from the upward slack
(over t0002-t0003) and, the cycle closing, 10 MWh go to the downward slack.  Before, block 2 started full from its
own free start while the chain level was 0: no slack at all.
  1b: storage investment at 1 per MWh (slack 10000): the solve builds the missing 10 MWh, no slack (before: none).
  1c: a ``round_trip`` storage (efficiency 1, flow 20 MW), and a ``separate`` one (charge / discharge 20 MW), on
      balance node ``e`` that carries the inflow: the rows act on its state node; 10 MWh up and 10 down slack on ``e``.
  1d: 5 of the 10 MWh retired in the period: the capacity in service is 5, so 15 up and 15 down.
  Also with ``bind_within_period_blended_weights`` (one period: the same cycle).

Case 2 — a blend (the X/Y example).  72 h timeline: blocks X = t0001-t0024 and Y = t0025-t0048, one base period Z
(t0049) = 0.5 X + 0.5 Y.  A 100 MWh storage, inflow −40 at X's hour 6 (t0006) and +40 at hour 7, −40 at Y's hour 18
(t0042) and +40 at hour 19; ``bind_forward_only_blended_weights`` with fix_start 0.1 (the chain starts at 10 MWh).
The real path of Z dips by 0.5·40 = 20 at hours 6 and 18.  The whole-block envelope sums the two dips: the lower row
is 10 + 0.5·(qX + qY) − 0.5·40 − 0.5·40 ≥ 0 (q = upward slack placed in a block before its dip, which raises the chain
by 0.5·q), so the energy the slack adds to Z, Σ_r w·q_r, is 30 (it demands 40 in store; the real dip needs 20, so
the bound over-restricts by 20).  Before: no slack (the real level dips to 10 − 20 = −10).
Case 3 — case 2 with fix_start 0.5 (50 MWh): the real level stays within 30-50, every row is slack: no slack.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._storage_view import NODE_PARAMETERS
from tests.db_utils import storage_rows

REPO = Path(__file__).resolve().parents[2]
SCHEMA_JSON = REPO / "flextool" / "schemas" / "spinedb_schema.json"
WS_B, FO_B = "bind_within_solve_blended_weights", "bind_forward_only_blended_weights"
WP_B = "bind_within_period_blended_weights"
PENALTY = 10000.0
TOL = 1e-6


def _m(data: dict, name: str) -> api.Map:
    return api.Map(list(data), list(data.values()), index_name=name)


def _steps(n: int) -> list[str]:
    return [f"t{i:04d}" for i in range(1, n + 1)]


def _run(tmp_path_factory, *, steps: int, blocks: dict[str, float], weights: dict[str, dict[str, float]],
         inflow: dict[str, float], storage: dict, built_in: str | None = None, invest: bool = False,
         solve: dict | None = None, outputs: bool = False):
    """Build, solve and return the step.  ``inflow`` (MWh per 1 h step, 0 elsewhere) is on the storage node ``s``
    (``node_is_the_storage``) or, with ``built_in`` (a storage_method), on balance node ``e`` whose built-in storage
    is ``S``.  With
    ``outputs`` also writes the result tables and returns ``(step, parquet folder)``."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.initialize_database import initialize_database

    work = tmp_path_factory.mktemp("rp_envelope")
    db_path = work / "tiny.sqlite"
    initialize_database(str(SCHEMA_JSON), str(db_path))
    url = f"sqlite:///{db_path.resolve().as_posix()}"
    names = _steps(steps)
    node = "e" if built_in else "s"
    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts"), ("node", node), ("solve", "sol")]
    values = [
        ("model", "flextool", "solves", api.Array(["sol"])),
        ("timeline", "tl", "timestep_duration", _m({t: 1.0 for t in names}, "time")),
        ("timeset", "ts", "timeline", "tl"),
        ("timeset", "ts", "timeset_duration", _m(blocks, "time")),
        ("timeset", "ts", "representative_period_weights",
         _m({b: _m(w, "representative_period") for b, w in weights.items()}, "base_period")),
        ("node", node, "inflow", _m({t: inflow.get(t, 0.0) for t in names}, "time")),
        ("node", node, "penalty_up", PENALTY),
        ("node", node, "penalty_down", PENALTY),
        ("solve", "sol", "solve_mode", "single_solve"),
        ("solve", "sol", "period_timeset", _m({"p1": "ts"}, "period")),
        ("solve", "sol", "realized_periods", api.Array(["p1"])),
        ("solve", "sol", "years_represented", _m({"p1": 1.0}, "period")),
    ]
    values += [("solve", "sol", k, v) for k, v in (solve or {}).items()]
    if invest:
        values += [("solve", "sol", "invest_periods", api.Array(["p1"])),
                   ("solve", "sol", "realized_invest_periods", api.Array(["p1"]))]
    entity_alternatives = [("node", (node,), "tiny", True)]
    if built_in:
        entities += [("storage", "S"), ("storage__node", ("S", "e"))]
        values += [("node", "e", "node_type", "balance")]
        values += [("storage", "S", k, v) for k, v in {"storage_method": built_in, **storage}.items()]
        entity_alternatives.append(("storage", ("S",), "tiny", True))
    else:
        s_entities, s_values = storage_rows("s", unit_size_energy=1.0,
                                            **{k: v for k, v in storage.items() if k in NODE_PARAMETERS})
        values += [("node", "s", k, v) for k, v in storage.items() if k not in NODE_PARAMETERS]
        entities += [tuple(e) for e in s_entities]
        values += [tuple(v) for v in s_values]
        entity_alternatives.append(("storage", ("s",), "tiny", True))
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(
            db, alternatives=[("tiny", "")], scenarios=[("tiny_s", False, "")],
            scenario_alternatives=[("tiny_s", "tiny", None)], entities=entities,
            entity_alternatives=entity_alternatives,
            parameter_values=[(c, e, p, v, "tiny") for c, e, p, v in values])
        assert not errors, errors[:5]
        db.commit_session("rp envelope tiny model")
    steps_out = run_chain_from_db(url, "tiny_s", work_folder=work / "w", keep_solutions=True)
    step = steps_out["sol"]
    assert step.solution is not None and step.solution.optimal
    if outputs:
        from tests.engine._unit_db import write_run_outputs
        out = tmp_path_factory.mktemp("rp_envelope_out")
        return step, write_run_outputs(steps_out, work / "w", "tiny_s", out)
    return step


def _values(step, var: str) -> dict[tuple, float]:
    frame = step.solution.value(var)
    if frame is None or frame.height == 0:
        return {}
    frame = frame.with_columns([pl.col(c).cast(pl.Utf8) for c in frame.columns if c != "value"])
    keys = [c for c in frame.columns if c != "value"]
    return {tuple(r[:-1]): r[-1] for r in frame.select(*keys, "value").iter_rows()}


def _slack(step, var: str, node: str) -> float:
    """MWh of slack ``var`` at ``node`` over the representative steps (1 h steps)."""
    return sum(v for k, v in _values(step, var).items() if k[0] == node)


# ── Case 1: consecutive weight-1 blocks ─────────────────────────────────────────────────────────────────────────

CASE1 = dict(steps=4, blocks={"t0001": 2.0, "t0003": 2.0},
             weights={"t0001": {"t0001": 1.0}, "t0003": {"t0003": 1.0}},
             inflow={"t0001": 10.0, "t0002": -10.0, "t0003": -10.0, "t0004": 10.0})


@pytest.mark.parametrize("method", [WS_B, WP_B])
def test_consecutive_blocks_share_the_stored_energy(tmp_path_factory, method):
    """10 MWh in store cannot serve the two discharges of 10 in consecutive blocks: 10 up, 10 down (before: 0).
    One period, so bind_within_period_blended_weights closes the same cycle as bind_within_solve_blended_weights."""
    step = _run(tmp_path_factory, **CASE1,
                storage={"number_of_existing_storages": 10.0, "storage_binding_method": method})
    assert _slack(step, "vq_state_up", "s") == pytest.approx(10.0, abs=TOL)
    assert _slack(step, "vq_state_down", "s") == pytest.approx(10.0, abs=TOL)


def test_consecutive_blocks_buy_the_missing_storage(tmp_path_factory):
    """Investment at 1 per MWh against slack at 10000: the store is built to the 20 MWh range of the chronological
    level (10 MWh built), no slack (before: nothing built)."""
    step = _run(tmp_path_factory, **CASE1, invest=True,
                storage={"number_of_existing_storages": 10.0, "storage_binding_method": WS_B,
                         "invest_method": "invest_no_limit", "invest_cost_energy": 1.0, "lifetime_technical": 1.0,
                         "discount_rate": 0.0})
    assert sum(_values(step, "v_invest_n").values()) == pytest.approx(10.0, abs=TOL)
    assert _slack(step, "vq_state_up", "s") == pytest.approx(0.0, abs=TOL)
    assert _slack(step, "vq_state_down", "s") == pytest.approx(0.0, abs=TOL)


def test_consecutive_blocks_on_retired_capacity(tmp_path_factory):
    """5 of the 10 MWh retired in p1 (retire_period, retire_min_period = retire_max_period = 5): the capacity in
    service, 5 MWh, is what rp_block_max_state and rp_inter_period_max_state hold (their retired term).  The
    discharges over t0002-t0003 take 20 with at most 5 in store: 15 up, and the cycle returns the 15 as down slack."""
    step = _run(tmp_path_factory, **CASE1, invest=True,
                storage={"number_of_existing_storages": 10.0, "storage_binding_method": WS_B,
                         "invest_method": "retire_period", "retire_min_period": 5.0, "retire_max_period": 5.0})
    assert sum(_values(step, "v_divest_n").values()) == pytest.approx(5.0, abs=TOL)
    assert _slack(step, "vq_state_up", "s") == pytest.approx(15.0, abs=TOL)
    assert _slack(step, "vq_state_down", "s") == pytest.approx(15.0, abs=TOL)


def test_consecutive_blocks_bound_a_round_trip_storage(tmp_path_factory):
    """The same on a built-in round_trip storage (10 MWh, 20 MW, efficiency 1): the slack is on its node e."""
    step = _run(tmp_path_factory, **CASE1, built_in="round_trip",
                storage={"unit_size_energy": 10.0, "unit_size_flow": 20.0, "number_of_existing_storages": 1.0,
                         "round_trip_efficiency": 1.0, "storage_binding_method": WS_B})
    assert _slack(step, "vq_state_up", "e") == pytest.approx(10.0, abs=TOL)
    assert _slack(step, "vq_state_down", "e") == pytest.approx(10.0, abs=TOL)


def test_consecutive_blocks_bound_a_separate_storage(tmp_path_factory):
    """The same on a built-in separate storage (10 MWh, charge and discharge 20 MW, efficiencies 1): the rows act on
    its state node S|state; 10 MWh up and 10 down slack on e."""
    step = _run(tmp_path_factory, **CASE1, built_in="separate",
                storage={"unit_size_energy": 10.0, "unit_size_charge": 20.0, "unit_size_discharge": 20.0,
                         "charge_efficiency": 1.0, "discharge_efficiency": 1.0, "number_of_existing_storages": 1.0,
                         "storage_binding_method": WS_B})
    assert _slack(step, "vq_state_up", "e") == pytest.approx(10.0, abs=TOL)
    assert _slack(step, "vq_state_down", "e") == pytest.approx(10.0, abs=TOL)


# ── Case 2 / 3: a blended base period ───────────────────────────────────────────────────────────────────────────

CASE2 = dict(steps=72, blocks={"t0001": 24.0, "t0025": 24.0},
             weights={"t0049": {"t0001": 0.5, "t0025": 0.5}},
             inflow={"t0006": -40.0, "t0007": 40.0, "t0042": -40.0, "t0043": 40.0})


def _weighted_up(step) -> float:
    """Σ_r w[Z,r]·q_r: the upward slack energy the blend adds to base period Z (w = 0.5 on X and on Y)."""
    return 0.5 * _slack(step, "vq_state_up", "s")


def _blend_storage(start: float) -> dict:
    return {"number_of_existing_storages": 100.0, "storage_binding_method": FO_B,
            "storage_start_end_method": "fix_start", "storage_state_start": start}


def test_blended_dip_is_bounded_by_the_whole_block_envelope(tmp_path_factory):
    """Chain start 10 MWh, the whole-block envelope demands 40 in store: 30 MWh of slack into Z (before: 0)."""
    step = _run(tmp_path_factory, **CASE2, storage=_blend_storage(0.1))
    assert _weighted_up(step) == pytest.approx(30.0, abs=TOL)


def test_blend_within_its_bounds_needs_no_slack(tmp_path_factory):
    """Chain start 50 MWh: the real level stays within 30-50 and no bound binds."""
    step = _run(tmp_path_factory, **CASE2, storage=_blend_storage(0.5))
    assert _slack(step, "vq_state_up", "s") == pytest.approx(0.0, abs=TOL)
    assert _slack(step, "vq_state_down", "s") == pytest.approx(0.0, abs=TOL)


# ── Case 2 with a window (representative_period_storage_window) ─────────────────────────────────────────────────

def test_window_bounds_each_dip_on_its_own(tmp_path_factory):
    """12 h windows: X dips in its first window (hour 6), Y in its second (hour 18), so each window row sees one dip
    of 0.5·40 = 20: 10 + 0.5·qX − 20 ≥ 0 (window 1) and 10 + 0.5·(qX + qY) − 20 ≥ 0 (window 2) ⇒ qX = 20, qY = 0, a
    weighted 10 MWh into Z: exact (the real level dips to 0 at hours 6 and 18).  The whole block demanded 30."""
    step = _run(tmp_path_factory, **CASE2, storage=_blend_storage(0.1),
                solve={"representative_period_storage_window": 12.0})
    assert _weighted_up(step) == pytest.approx(10.0, abs=TOL)


def test_window_as_long_as_the_block_is_the_whole_block(tmp_path_factory):
    """A 24 h window on 24 h blocks is one window per block: the whole-block value, 30."""
    step = _run(tmp_path_factory, **CASE2, storage=_blend_storage(0.1),
                solve={"representative_period_storage_window": 24.0})
    assert _weighted_up(step) == pytest.approx(30.0, abs=TOL)


def test_blend_of_blocks_of_different_lengths_takes_whole_blocks(tmp_path_factory, coded_log):
    """X (24 h) dips at its hour 18, Y (12 h, t0025-t0036) at its hour 6.  Aligned 12 h windows would see the dips
    apart (demand 20, slack 10); with blocks of different lengths the solve takes whole blocks (W-0595): both dips
    add up, 10 + 0.5·(qX + qY) − 20 − 20 ≥ 0 ⇒ a weighted 30 MWh into Z."""
    step = _run(tmp_path_factory, steps=72, blocks={"t0001": 24.0, "t0025": 12.0},
                weights={"t0049": {"t0001": 0.5, "t0025": 0.5}},
                inflow={"t0018": -40.0, "t0019": 40.0, "t0030": -40.0, "t0031": 40.0},
                storage=_blend_storage(0.1), solve={"representative_period_storage_window": 12.0})
    assert _weighted_up(step) == pytest.approx(30.0, abs=TOL)
    assert any(ln.endswith("[W-0595]") and "p1/t0049" in ln for ln in coded_log().splitlines())


# ── The stored level rebuilt on the base period's time steps (storage_state_rp_dt_e) ────────────────────────────

def _level(folder):
    from flextool.lean_parquet import read_lean_parquet

    df = read_lean_parquet(folder / "storage_state_rp_dt_e.parquet")
    df = df.droplevel(0, axis=1) if df.columns.nlevels > 1 else df
    return df["s"]


@pytest.mark.parametrize(("window", "end"), [(None, 40.0), (12.0, 20.0)], ids=["whole_block", "window_12h"])
def test_rebuilt_level_of_the_blended_base_period(tmp_path_factory, window, end):
    """Z's level on its 24 time steps t0049-t0072: the chain level at its end (10 + the weighted slack: 40 whole
    block, 20 with 12 h windows) and never below empty; with 12 h windows the bound is exact, so the level reaches 0
    at the dips (hours 6 and 18: 20 + 0.5·(−40) = 0)."""
    step, folder = _run(tmp_path_factory, **CASE2, storage=_blend_storage(0.1), outputs=True,
                        solve={} if window is None else {"representative_period_storage_window": window})
    level = _level(folder)
    times = [str(t) for t in level.index.get_level_values("time")]
    assert times == [f"t{i:04d}" for i in range(49, 73)]
    assert float(level.iloc[-1]) == pytest.approx(end, abs=TOL)
    assert float(level.min()) >= -TOL
    inter = _values(step, "v_state_inter")
    assert inter[("s", "p1", "t0049")] == pytest.approx(end, abs=TOL)
    if window is not None:
        assert float(level.iloc[5]) == pytest.approx(0.0, abs=TOL)
        assert float(level.iloc[17]) == pytest.approx(0.0, abs=TOL)
