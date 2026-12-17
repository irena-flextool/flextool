"""The storage forward check, the release of a storage's fixes and the last-resort slack of a market design
(``specs/market_simulation/m2b/spec.md``, hand derivations there).

Tiny models built from the schema JSON (never a checked-in ``.sqlite``), with the helpers of ``test_market_fixes``.
Timeline t01..t08, 1 h, one period p1; node ``elec`` (penalty 10 000 CUR/MWh both ways); ``gas`` 100 MW at 30
CUR/MWh.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._storage_view import NODE_PARAMETERS
from tests._support.coded_warnings import capture_coded
from tests.db_utils import storage_rows
from tests.engine._unit_db import utf8
from tests.engine.test_market_fixes import STEPS, design, fixes, flow_mw, realized, run, series, stage, tmap
from tests.engine.test_market_lowering import _cells, _gas

pytestmark = pytest.mark.solver


def _reservoir(pump: bool, loss: float = 0.0, aux: bool = False, min_load: float = 0.0):
    """``res`` 50 MWh full at the start (fix_start 1), forward only; ``hydro`` res → elec 100 MW in group
    ``hydro``; demand 30, 50, 50, 150, then 50.  *pump*: ``pump`` elec → res 10 MW at 5 CUR/MWh (free).  *loss*:
    res's self_discharge_loss per hour.  *aux*: hydro also feeds node ``aux`` (no demand), which makes it a
    multi-output (indirect) unit.  *min_load*: hydro has integer start-ups and this min load."""
    g_ent, g_val = _gas()
    entities = [("unit", "hydro"), ("node", "res"), ("unit__inputNode", ("hydro", "res")),
                ("unit__outputNode", ("hydro", "elec")), ("group", "hydro"), ("group__unit", ("hydro", "hydro")),
                *g_ent]
    values = [("node", "elec", "inflow", series([-30.0, -50.0, -50.0, -150.0, -50.0, -50.0, -50.0, -50.0])),
              ("unit", "hydro", "existing", 100.0), ("unit", "hydro", "efficiency", 1.0), *g_val]
    active = [("unit", "gas"), ("unit", "hydro"), ("node", "res"), ("storage", "res")]
    if aux:
        entities += [("node", "aux"), ("unit__outputNode", ("hydro", "aux"))]
        values += [("node", "aux", "node_type", "balance"), ("node", "aux", "penalty_up", 10000.0),
                   ("node", "aux", "penalty_down", 10000.0)]
        active.append(("node", "aux"))
    if min_load:
        values += [("unit", "hydro", "startup_method", "integer"), ("unit", "hydro", "min_load", min_load)]
    if pump:
        entities += [("unit", "pump"), ("unit__inputNode", ("pump", "elec")), ("unit__outputNode", ("pump", "res"))]
        values += [("unit", "pump", "existing", 10.0), ("unit", "pump", "efficiency", 1.0),
                   ("unit__outputNode", ("pump", "res"), "other_operational_cost", 5.0)]
        active.append(("unit", "pump"))
    res = {"unit_size_energy": 50.0, "number_of_existing_storages": 1.0, "storage_binding_method": "bind_forward_only",
           "storage_start_end_method": "fix_start", "storage_state_start": 1.0, "penalty_up": 20000.0,
           "penalty_down": 20000.0}
    if loss:
        res["self_discharge_loss"] = loss
    values += [("node", "res", k, v) for k, v in res.items() if k not in NODE_PARAMETERS]
    s_entities, s_values = storage_rows("res", **{k: v for k, v in res.items() if k in NODE_PARAMETERS})
    entities += [tuple(e) for e in s_entities]
    values += [tuple(v) for v in s_values]
    return entities, values, active


def _intraday() -> dict:
    """``id`` decides at 0, 4 with a 1 h lead: its fixes hold t02..t05, then t06..t08."""
    return stage(4.0, 6.0, lead_time=1.0, fixing_duration=4.0, fixes=fixes("flow", "hydro"))


def _run_reservoir(tmp_path, pump: bool, decisions: str = "flow", **case):
    intraday = _intraday()
    if decisions != "flow":
        intraday["fixes"] = tmap(dict.fromkeys(decisions.split(","), "hydro"), "decision_type")
    solves = {"market": design("id", "rt"), "rt": stage(1.0, 1.0), "id": intraday}
    with capture_coded() as got:
        steps = run(tmp_path, lambda: _reservoir(pump, **case), solves, ["market"])
    return steps, got


def test_a_discharge_the_realized_level_cannot_follow_is_lowered(tmp_path):
    """id0 holds hydro 0, 0, 50, 0 over t02..t05 (all 50 MWh at t04).  rt0 (t01 free) runs hydro 30 → 20 MWh left;
    rt3 at t04: 20 − 50 < 0 with one discharge and no free flow → 50 → 20 MW."""
    steps, got = _run_reservoir(tmp_path, pump=False)
    assert flow_mw(steps["id_roll_0"], "hydro") == dict(zip(STEPS[:6], [0.0, 0.0, 0.0, 50.0, 0.0, 0.0]))
    assert _cells(steps["rt_roll_3"].flex_data.p_fix_flow) == {"t04": 20.0}
    assert realized(steps, "rt", lambda s: flow_mw(s, "hydro")) == dict(
        zip(STEPS, [30.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0]))
    assert realized(steps, "rt", lambda s: flow_mw(s, "gas")) == dict(
        zip(STEPS, [0.0, 50.0, 50.0, 100.0, 50.0, 50.0, 50.0, 50.0]))
    assert got.names("W-0599") == ["hydro"]
    assert "step (p1, t04) hydro (res -> elec): 50 -> 20 MW (storage res below its minimum)" in got.detail(
        "W-0599", "hydro")


def test_a_storage_with_a_free_flow_releases_its_fixes_for_the_rest_of_the_window(tmp_path):
    """With the free pump (10 MW) the highest level rt3 can reach is 20 + 10 − 50 < 0: hydro's fixes are released
    from t04 to the end of id0's window (t05); rt3 runs hydro 20 (pumping only deepens the shortfall)."""
    steps, got = _run_reservoir(tmp_path, pump=True)
    assert _cells(steps["rt_roll_2"].flex_data.p_fix_flow) == {"t03": 0.0}
    assert _cells(steps["rt_roll_3"].flex_data.p_fix_flow) == {}
    assert _cells(steps["rt_roll_4"].flex_data.p_fix_flow) == {}
    assert realized(steps, "rt", lambda s: flow_mw(s, "hydro")) == dict(
        zip(STEPS, [30.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0]))
    assert "step (p1, t04) hydro (res -> elec): 50 -> released (storage res cannot follow its fixes)" in got.detail(
        "W-0599", "hydro")


def test_the_check_follows_the_self_discharge(tmp_path):
    """res loses 10 % per hour: h = ln 1.1, a step keeps S·e^{−h} + k·E with k = (1 − e^{−h}) / h (nodeBalance_eq).
    rt0 runs hydro 30: S1 = 50/1.1 − 30k; t02, t03 idle: S3 = S1/1.1²; rt3 can discharge F with S3/1.1 − kF = 0."""
    import math

    steps, _got = _run_reservoir(tmp_path, pump=False, loss=0.1)
    h = math.log(1.1)
    k = (1.0 - 1.0 / 1.1) / h
    s1 = 50.0 / 1.1 - 30.0 * k
    expected = s1 / 1.1 ** 3 / k
    assert realized(steps, "rt", lambda s: flow_mw(s, "hydro"))["t01"] == 30.0
    assert _cells(steps["rt_roll_3"].flex_data.p_fix_flow)["t04"] == pytest.approx(expected, abs=1e-5)


def test_a_storage_drained_by_a_multi_output_unit_is_released(tmp_path):
    """hydro also feeds ``aux`` (fixed 0): an indirect unit whose input from res follows its two fixed outputs.  At
    rt3 the draw 50 exceeds the 20 MWh left and the unit has several outputs: its fixes are released (t04, t05)."""
    steps, got = _run_reservoir(tmp_path, pump=False, aux=True)
    assert _cells(steps["rt_roll_3"].flex_data.p_fix_flow) == {}
    assert _cells(steps["rt_roll_4"].flex_data.p_fix_flow) == {}
    assert realized(steps, "rt", lambda s: flow_mw(s, "hydro"))["t04"] == 20.0
    assert "storage res cannot follow its fixes" in got.detail("W-0599", "hydro")


def test_a_release_also_frees_the_units_online(tmp_path):
    """id fixes hydro's online too (integer, min load 0.25): online 1 at t04 only.  The release at rt3 (pump free)
    drops the online fixes of t04 and t05 with the flows."""
    steps, _got = _run_reservoir(tmp_path, pump=True, decisions="flow,online", min_load=0.25)
    assert _cells(steps["rt_roll_2"].flex_data.p_fix_online) == {"t03": 0.0}
    assert _cells(steps["rt_roll_3"].flex_data.p_fix_online) == {}
    assert _cells(steps["rt_roll_4"].flex_data.p_fix_online) == {}


def _linked():
    """``wind`` 100 MW on a fixed profile 0.8, 0.2, …; ``gen`` 100 MW at 10 in group ``grp``; user constraint
    gen + wind ≤ 100; demand 150."""
    g_ent, g_val = _gas()
    entities = [("unit", "wind"), ("unit__outputNode", ("wind", "elec")), ("profile", "wp"),
                ("unit__node__profile", ("wind", "elec", "wp")), ("unit", "gen"), ("unit__outputNode", ("gen", "elec")),
                ("group", "grp"), ("group__unit", ("grp", "gen")), ("constraint", "link"), *g_ent]
    link = tmap({"link": 1.0}, "constraint")
    values = [("node", "elec", "inflow", series([-150.0] * 8)),
              ("unit", "wind", "existing", 100.0), ("unit", "wind", "efficiency", 1.0),
              ("profile", "wp", "profile", series([0.8, 0.2] * 4)),
              ("unit__node__profile", ("wind", "elec", "wp"), "profile_method", "fixed"),
              ("unit", "gen", "existing", 100.0), ("unit", "gen", "efficiency", 1.0),
              ("unit__outputNode", ("gen", "elec"), "other_operational_cost", 10.0),
              ("constraint", "link", "sense", "less_than"), ("constraint", "link", "constant", 100.0),
              ("unit__outputNode", ("gen", "elec"), "constraint_flow_coeff", link),
              ("unit__outputNode", ("wind", "elec"), "constraint_flow_coeff", link), *g_val]
    return entities, values, [("unit", "wind"), ("unit", "gen"), ("unit", "gas"), ("profile", "wp"),
                              ("constraint", "link")]


def test_a_fix_that_breaks_a_user_constraint_takes_the_slack_at_the_node_penalty(tmp_path):
    """da (2 h steps) sees wind 50: gen 50 at both hours.  rt t01: wind 80 + gen 50 > 100: the slack takes 30 MW of
    the fix (gen 20, gas 50) at elec's penalty: objective (20·10 + 50·30 + 30·10 000) · 8 760 / 8 (the 8 h timeline
    stands for a year: w_op = Δt / period_share) = 301 700 · 1 095.  t02 holds 50."""
    solves = {"market": design("da", "rt"), "rt": stage(1.0, 1.0),
              "da": stage(4.0, 4.0, "full2", new_stepduration=2.0, fixes=fixes("flow", "grp"))}
    with capture_coded() as got:
        steps = run(tmp_path, _linked, solves, ["market"], timesets=("full", "full2"))
    assert flow_mw(steps["da_roll_0"], "gen") == {"t01": 50.0, "t03": 50.0}
    assert realized(steps, "rt", lambda s: flow_mw(s, "gen")) == dict(zip(STEPS, [20.0, 50.0] * 4))
    slack = utf8(steps["rt_roll_0"].solution.value("vq_flow_fix"))
    assert [round(v * 100.0, 6) for v in slack["value"].to_list()] == [30.0]
    assert steps["rt_roll_0"].solution.obj == pytest.approx(301_700.0 * 8760.0 / 8.0, rel=1e-9)
    assert got.names("W-0700") == ["gen"]
    assert "step (p1, t01) gen (gen -> elec): fixed 50 MW, held 20 MW (30 MW at the penalty of elec)" in got.detail(
        "W-0700", "gen")


def _chp():
    """``chp`` fuel → elec + heat, 100 MW, integer, min load 0.5, capacity_min_coeff 0.5 on heat (heat ≥ 25 MW per
    unit online); demand elec 70, 0, heat 30, 0 (repeated); ``gas`` and ``boiler`` 100 MW at 30."""
    g_ent, g_val = _gas()
    entities = [("node", "fuel"), ("node", "heat"), ("commodity", "coal"), ("commodity__node", ("coal", "fuel")),
                ("unit", "chp"), ("unit__inputNode", ("chp", "fuel")), ("unit__outputNode", ("chp", "elec")),
                ("unit__outputNode", ("chp", "heat")), ("unit", "boiler"), ("unit__outputNode", ("boiler", "heat")),
                ("group", "thermal"), ("group__unit", ("thermal", "chp")), *g_ent]
    values = [("node", "elec", "inflow", series([-70.0, 0.0] * 4)),
              ("node", "heat", "inflow", series([-30.0, 0.0] * 4)), ("node", "heat", "node_type", "balance"),
              ("node", "heat", "penalty_up", 10000.0), ("node", "heat", "penalty_down", 10000.0),
              ("node", "fuel", "node_type", "commodity"), ("commodity", "coal", "price", 10.0),
              ("unit", "chp", "existing", 100.0), ("unit", "chp", "efficiency", 1.0),
              ("unit", "chp", "startup_method", "integer"), ("unit", "chp", "min_load", 0.5),
              ("unit__outputNode", ("chp", "heat"), "capacity_min_coeff", 0.5),
              ("unit", "boiler", "existing", 100.0), ("unit", "boiler", "efficiency", 1.0),
              ("unit__outputNode", ("boiler", "heat"), "other_operational_cost", 30.0), *g_val]
    return entities, values, [("node", "fuel"), ("node", "heat"), ("commodity", "coal"), ("unit", "chp"),
                              ("unit", "boiler"), ("unit", "gas")]


def test_a_per_output_floor_the_averaged_fixes_miss_lowers_the_units_online(tmp_path):
    """da hourly: chp online 1, 0 with elec 70, heat 30.  rt at 2 h steps reads online 0.5 (→ 1 unit), elec 35, heat
    15: Σ 50 meets min load, but heat 15 < 25 → n′ = floor(15 / 25) = 0 and the flows 0; gas 35, boiler 15."""
    solves = {"market": design("da", "rt"), "rt": stage(2.0, 2.0, "full2", new_stepduration=2.0),
              "da": stage(4.0, 4.0, fixes=tmap({"online": "thermal", "flow": "thermal"}, "decision_type"))}
    steps = run(tmp_path, _chp, solves, ["market"], timesets=("full", "full2"))
    assert flow_mw(steps["da_roll_0"], "chp") == dict(zip(STEPS[:4], [70.0, 0.0, 70.0, 0.0]))
    assert _cells(steps["rt_roll_0"].flex_data.p_fix_online) == {"t01": 0.0}
    rt0 = steps["rt_roll_0"]
    fix = utf8(rt0.flex_data.p_fix_flow.frame).filter(pl.col("t") == "t01")
    assert sorted(fix["value"].to_list()) == [0.0, 0.0]
    assert realized(steps, "rt", lambda s: flow_mw(s, "gas")) == {"t01": 35.0, "t03": 35.0, "t05": 35.0, "t07": 35.0}


# ---------------------------------------------------------------------------
# The ledger releases the rest of a window (pure)
# ---------------------------------------------------------------------------


def test_the_ledger_releases_the_rest_of_a_window_and_keeps_a_later_one():
    """A writer over [0, 4) fixes 10 MW on t01..t04, a second over [4, 8) 20 MW on t05..t08.  A release from t02
    removes t02..t04 (the rest of the first window), not the second window."""
    from flextool.engine.solve._fix_ledger import FixLedger
    from tests.engine.test_market_fixes import _flow, _ledger_time, _read, _roll

    ledger = FixLedger([("p1", t, float(i), 1.0) for i, t in enumerate(STEPS)])
    hourly = [(t, 1.0) for t in STEPS]
    ledger.write(_roll(0.0, 4.0), _flow(dict.fromkeys(STEPS[:4], 10.0)), _ledger_time(hourly[:4]))
    ledger.write(_roll(4.0, 8.0), _flow(dict.fromkeys(STEPS[4:], 20.0)), _ledger_time(hourly[4:]))
    released = pl.DataFrame({"process": ["u"], "source": ["u"], "sink": ["n"], "period": ["p1"], "step": ["t02"]})
    ledger.release({"flow": released}, _ledger_time([("t02", 1.0)]))
    assert _read(ledger, hourly) == {"t01": 10.0, **dict.fromkeys(STEPS[4:], 20.0)}
