"""Configuration guards and warnings of storage in solves on representative periods.

* A rolling_window solve on representative periods stops with a configuration error (rolling over representative
  periods is not supported; before, its *_blended_weights nodes bound forward only).
* A plain bind_within_solve / bind_within_period / bind_intraperiod_blocks node in a solve on representative
  periods runs with a warning (owner decision 2026-11-19; before a configuration error): the level moves from one
  representative period into the next without their weights while the flows count with them.  That is reasonable
  with equal weights or storage whose inflow timing does not matter; with unequal weights and a timed inflow, as in
  the reproduction below, energy charged in a period of low weight serves one of high weight.
* A bind_intraperiod_blocks storage with fix_start_end in such a solve has the LP of the method that the reference
  names for it, and delivers no energy that it did not take in.
* A storage node with balance slack linked to a node with penalty_method off is named in a warning.
* A solve on representative periods that hands its storage plan (plans_to_lower_solve_periods) to a solve it contains
  stops before it is solved for a storage the plan cannot carry: fix_usage / fix_price (the plan is a level) and
  fix_quantity / follow_quantity without a *_blended_weights binding method (no chronological level), and for a
  contained solve on another timeline in a handed period.  Blended fix_quantity / follow_quantity storages run (the
  level plan, tests/engine/test_storage_level_plan.py).

The tiny tank model of ``test_rolling_storage_scopes`` (built from the schema JSON, never a checked-in ``.sqlite``),
on a representative-period timeset ``rp``: timeline t01..t16 (1 h), base periods t01, t05, t09, t13 (4 h each);
representative period A = t01-t04 (stands for base t01, weight 1) and B = t09-t12 (stands for bases t05, t09 and
t13, weight 3).  The charger ``gen`` (10 MW, 1 CUR/MWh) is available only in A, the load (5 MW) is drawn only in B.
"""
from __future__ import annotations

import contextlib
import copy
import io

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.engine import test_rolling_storage_scopes as T
from tests.engine._lp_rows import assert_same_lp
from tests.engine._unit_db import build, utf8
from tests.update_flextool._rerun import upgrade_from_89

LOAD_B = {t: 5.0 for t in ("t09", "t10", "t11", "t12")}
GEN_A = {t: 1.0 for t in ("t01", "t02", "t03", "t04")}
WEIGHTS = {"t01": ("t01", 1.0), "t05": ("t09", 1.0), "t09": ("t09", 1.0), "t13": ("t09", 1.0)}


def _rp_solve(**extra) -> dict:
    return {"solve_mode": "single_solve", "period_timeset": T.tmap({"p1": "rp"}, "period"),
            "years_represented": T.tmap({"p1": 1.0}, "period"), "realized_periods": T.arr(["p1"]), **extra}


def _run_rp(tmp_path, tanks: dict[str, str], solve: dict | None = None, **tank) -> dict:
    """The tank model on the representative periods A and B, a tank of its own per ``{suffix: storage_binding_method}`` of
    *tanks*, with a free start, or the start and end of ``tank``.  The timeset ``plain`` holds the steps of A and B without
    representative periods."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_handle import open_database_mapping

    tmp_path.mkdir(parents=True, exist_ok=True)
    url = T.build_db(tmp_path, {"rp_solve": solve or _rp_solve()}, top=["rp_solve"],
                     timesets={ts: {"t01": 4.0, "t09": 4.0} for ts in ("rp", "plain")},
                     systems={x: {"tank": {"storage_binding_method": method, "storage_start_end_method": "fix_nothing", **tank},
                                  "load": LOAD_B, "gen": GEN_A} for x, method in tanks.items()})
    rpw = api.Map(list(WEIGHTS), [api.Map([rep], [w], index_name="representative_period")
                                  for rep, w in WEIGHTS.values()], index_name="base_period")
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(db, parameter_values=[
            ("timeset", "rp", "representative_period_weights", rpw, T.ALT)])
        assert not errors, errors
        db.commit_session("rp weights")
    with contextlib.redirect_stdout(io.StringIO()):
        steps = run_chain_from_db(url, T.SCENARIO, work_folder=tmp_path / "work", keep_solutions=True)
    for step in steps.values():
        assert step.solution is not None and step.solution.optimal
    return steps


def _weighted_mwh(step, process: str) -> float:
    """Σ_t timestep weight × flow × step duration of ``process`` (MWh the solve counts for the whole period)."""
    fd = step.flex_data
    flows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == process)
    weight = utf8(fd.p_timestep_weight.frame).select("d", "t", pl.col("value").alias("w"))
    unitsize = dict(zip(*[utf8(fd.p_unitsize.frame)[c].to_list() for c in ("p", "value")]))
    joined = flows.join(weight, on=["d", "t"], how="left").with_columns(pl.col("w").fill_null(1.0))
    return float((joined["value"] * joined["w"]).sum() * unitsize[process])   # 1 h steps


def _unserved_mwh(step, node: str) -> float:
    """Σ_t timestep weight × the slack that serves the load of ``node`` (MWh the solve counts for the whole period)."""
    fd = step.flex_data
    slack = utf8(step.solution.value("vq_state_up")).filter(pl.col("n") == node)
    joined = slack.join(utf8(fd.p_timestep_weight.frame).select("d", "t", w="value"), on=["d", "t"], how="left")
    assert joined.height == 8 and joined["w"].null_count() == 0
    return float((joined["value"] * joined["w"]).sum())       # MW, 1 h steps


BLENDED = {"bind_within_solve": "bind_within_solve_blended_weights",
           "bind_within_period": "bind_within_period_blended_weights",
           "bind_intraperiod_blocks": "bind_within_period_blended_weights"}
#: The load of B, 5 MW in four hours, stands for three of the four base periods: weight 3 · 4 / 8 = 1.5.
LOAD_MWH = 1.5 * 20.0


def test_plain_cycle_on_representative_periods_warns_and_moves_energy_unweighted(tmp_path, coded_log):
    """The documented warning case (battery investigation, variant C): the plain cycle runs v_state from A's last
    step into B's first step unweighted, so the 20 MWh charged once in A (weight 1) serve the load of B in all three
    base periods it stands for: weighted, the solve delivers three times what it charged (the timestep weights are
    the representative weights × blocks / base periods: 0.5 for A, 1.5 for B), and leaves no load unserved.  The
    run solves and prints one warning line naming the nodes, and in the details the blended variant of each."""
    tanks = dict(zip(("_1", "_2", "_3"), BLENDED))
    plain = _run_rp(tmp_path, tanks)["rp_solve"]
    for x, method in tanks.items():
        assert _weighted_mwh(plain, f"gen{x}") == pytest.approx(0.5 * 20.0, abs=1e-6), method
        assert _weighted_mwh(plain, f"dis{x}") == pytest.approx(LOAD_MWH, abs=1e-6), method
        assert _unserved_mwh(plain, f"load{x}") == pytest.approx(0.0, abs=1e-6), method
    log = coded_log()
    assert [ln for ln in log.splitlines() if ln.endswith("[W-0539]")] == [
        "Warning: storage in 'rp_solve' cycles over representative periods unweighted (3 cases, e.g. 'tank_1') [W-0539]"], log
    assert "W-0539 all cases in solve 'rp_solve': tank_1; tank_2; tank_3" in log.splitlines()
    for x, method in tanks.items():
        assert (f"W-0539 tank{x}: {method} on representative timeset(s) rp; {BLENDED[method]} weights the transfer"
                in log.splitlines())


def test_weighted_or_per_period_cycles_run(tmp_path, coded_log):
    """The blended variants link A and B by their weights on the base-period chain: what the tank delivers is at most what
    it was charged with, so a part of the load is not served.  bind_within_timeblock cycles within each representative
    period (one timeset block each): energy is not carried between them, and the load of B, where nothing charges the
    tank, is not served from A.  No warning names them."""
    tanks = {"_solve": "bind_within_solve_blended_weights", "_period": "bind_within_period_blended_weights",
             "_block": "bind_within_timeblock"}
    step = _run_rp(tmp_path, tanks)["rp_solve"]
    assert "W-0539" not in coded_log()
    for x in tanks:
        charged, delivered = _weighted_mwh(step, f"gen{x}"), _weighted_mwh(step, f"dis{x}")
        assert delivered <= charged + 1e-6, x
        assert charged <= 0.5 * 40.0 + 1e-6, x                # 10 MW in the four hours of A
        assert _unserved_mwh(step, f"load{x}") == pytest.approx(LOAD_MWH - delivered, abs=1e-6), x
    assert _weighted_mwh(step, "dis_block") == pytest.approx(0.0, abs=1e-6)


HALF_TO_HALF = {"storage_start_end_method": "fix_start_end", "storage_state_start": 0.5, "storage_state_end": 0.5}


def test_fix_start_end_blocks_chain_on_the_base_periods(tmp_path):
    """bind_intraperiod_blocks with fix_start_end is run as bind_forward_only_blended_weights (reference/storages.md):
    the two LPs are the same.

    By hand: the tank ends as it starts and B stands for three base periods, so the charge in A is three times the
    discharge in B.  The charger gives at most 4 · 10 = 40 MWh, so B gets 40 / 3 of its 20 MWh and 20 / 3 are unserved.
    With the weights 0.5 (A) and 1.5 (B): 20 MWh charged at 1 CUR, 20 delivered and 10 unserved at 10 000 CUR, for the
    8 h of a year of 8760 h: (20 · 1 + 10 · 10 000) · 1095 = 109 521 900.  Before, the tank also had block rows, which
    served the whole load without a charge: 0."""
    blocks = _run_rp(tmp_path / "blocks", {"": "bind_intraperiod_blocks"}, **HALF_TO_HALF)["rp_solve"]
    assert blocks.solution.obj == pytest.approx(109_521_900.0, rel=1e-9)
    assert _weighted_mwh(blocks, "gen") == pytest.approx(20.0, abs=1e-6)
    assert _weighted_mwh(blocks, "dis") == pytest.approx(20.0, abs=1e-6)
    blended = _run_rp(tmp_path / "blended", {"": "bind_forward_only_blended_weights"}, **HALF_TO_HALF)["rp_solve"]
    assert_same_lp(blocks, blended)


def test_fix_start_end_blocks_cycle_per_timeblock_beside_a_period_without_representative_periods(tmp_path):
    """The same tank in a solve whose p1 has the representative periods and p2 not: it is run as bind_within_timeblock.

    By hand: no energy moves from A to B, so the whole load is unserved: 1.5 · 20 MWh in p1 and 20 MWh in p2, at
    10 000 CUR · 1095 = 547 500 000.  Before, the block rows moved the energy: 43 800."""
    mixed = _rp_solve(period_timeset=T.tmap({"p1": "rp", "p2": "plain"}, "period"),
                      years_represented=T.tmap({"p1": 1.0, "p2": 1.0}, "period"), realized_periods=T.arr(["p1", "p2"]))
    blocks = _run_rp(tmp_path / "blocks", {"": "bind_intraperiod_blocks"}, mixed, **HALF_TO_HALF)["rp_solve"]
    assert blocks.solution.obj == pytest.approx(547_500_000.0, rel=1e-9)
    timeblock = _run_rp(tmp_path / "timeblock", {"": "bind_within_timeblock"}, mixed, **HALF_TO_HALF)["rp_solve"]
    assert_same_lp(blocks, timeblock)


def test_rolling_solve_on_representative_periods_is_an_error(tmp_path):
    rolling = _rp_solve(solve_mode="rolling_window", rolling_solve_jump=8.0, rolling_solve_horizon=12.0)
    with pytest.raises(FlexToolConfigError) as exc:
        _run_rp(tmp_path, {"": "bind_within_solve_blended_weights"}, rolling)
    assert ("Solve 'rp_solve' is a rolling_window solve on representative periods (timeset(s) rp have "
            "representative_period_weights): rolling over representative periods is not supported.") in str(exc.value)


def test_storage_slack_beside_a_hard_balance_is_warned_once(tmp_path, coded_log):
    """A tank (balance slack on) feeds its load node through a unit: with penalty_method off on the load node (*hard*)
    the tank's slack can serve the load at the tank's penalty, one warning line for the rolling solve (its four rolls) names
    the storage node and, in the details, the pair.  The system whose load node has a slack (*soft*) is not named; where no
    load node of the model has a slack, both tanks are."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_handle import open_database_mapping

    solve = {"solve_mode": "rolling_window", "rolling_solve_jump": 4.0, "rolling_solve_horizon": 8.0,
             "rolling_duration": 16.0, "period_timeset": T.tmap({"p1": "full"}, "period"),
             "years_represented": T.tmap({"p1": 1.0}, "period"), "realized_periods": T.arr(["p1"])}
    url = T.build_db(tmp_path, {"st": solve}, top=["st"], systems={
        x: {"load": {t: 5.0 for t in ("t05", "t06")}, "gen": {t: 1.0 for t in ("t01", "t02")}} for x in ("_hard", "_soft")})
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(db, parameter_values=[
            ("node", f"load{x}", "penalty_method", method, T.ALT) for x, method in (("_hard", "off"), ("_soft", "regular"))])
        assert not errors, errors
        db.commit_session("penalty method")
    steps = run_chain_from_db(url, T.SCENARIO, work_folder=tmp_path / "work", keep_solutions=True)
    assert len(steps) == 4
    log = coded_log()
    hits = [line for line in log.splitlines() if line.endswith("[W-0537]")]
    assert hits == ["Warning: storage slack in solve 'st' can bypass a linked hard balance ('tank_hard') [W-0537]"], log
    assert "W-0537 tank_hard: linked to penalty_method off node(s) load_hard" in log

    data = copy.copy(next(iter(steps.values())).flex_data)              # the first roll with both load nodes hard
    data.nodeBalance_penalty_off = pl.DataFrame({"n": ["load_hard", "load_soft"]}, schema=data.nodeBalance_penalty_off.schema)
    with capture_coded() as got:
        build(data)
    assert got.names("W-0537") == ["tank_hard", "tank_soft"]


def _run_nested(tmp_path, *, tank: dict, bat: dict, timeset: str = "rp", plans: bool = True,
                other_timeline: bool = False, before_run=None) -> dict:
    """The tank model with the single solve ``inv`` over p1 on ``timeset`` that contains the rolling solve ``disp``
    on ``full`` (horizon 6 h, jump 4 h), and a built-in round_trip storage ``bat`` (20 MWh, 10 MW) on ``load``.
    ``tank`` / ``bat``: their storage_binding_method and storage_nested_method.  ``inv`` has
    plans_to_lower_solve_periods [p1] when ``plans``; with ``other_timeline`` ``disp`` uses ``full2``, a timeset of a
    second timeline ``tl2`` with the same steps.  *before_run*: called with the database's URL."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_handle import open_database_mapping

    tmp_path.mkdir(parents=True, exist_ok=True)
    p1 = {"years_represented": T.tmap({"p1": 1.0}, "period"), "realized_periods": T.arr(["p1"])}
    inv = {"solve_mode": "single_solve", "period_timeset": T.tmap({"p1": timeset}, "period"),
           "contains_solves": T.arr(["disp"]), **p1}
    if plans:
        inv["plans_to_lower_solve_periods"] = T.arr(["p1"])
    disp = {"solve_mode": "rolling_window", "rolling_solve_horizon": 6.0, "rolling_solve_jump": 4.0,
            "period_timeset": T.tmap({"p1": "full2" if other_timeline else "full"}, "period"), **p1}
    url = T.build_db(tmp_path, {"inv": inv, "disp": disp}, top=["inv"],
                     systems={"": {"tank": {"storage_start_end_method": "fix_nothing", **tank}, "load": LOAD_B, "gen": GEN_A}},
                     timesets={"rp": {"t01": 4.0, "t09": 4.0}})
    rpw = api.Map(list(WEIGHTS), [api.Map([rep], [w], index_name="representative_period")
                                  for rep, w in WEIGHTS.values()], index_name="base_period")
    bat_values = {"storage_method": "round_trip_combined_limit", "unit_size_energy": 20.0, "unit_size_flow": 10.0,
                  "number_of_existing_storages": 1.0, "efficiency": 1.0,
                  "storage_start_end_method": "fix_nothing", **bat}
    entities = [("storage", "bat"), ("storage__node", ("bat", "load"))]
    values = [("timeset", "rp", "representative_period_weights", rpw, T.ALT)]
    if other_timeline:
        entities += [("timeline", "tl2"), ("timeset", "full2")]
        values += [("timeline", "tl2", "timestep_duration", T.tmap({t: 1.0 for t in T.STEPS}), T.ALT),
                   ("timeset", "full2", "timeline", "tl2", T.ALT),
                   ("timeset", "full2", "timeset_duration", T.tmap({"t01": 16.0}), T.ALT)]
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(
            db, entities=entities, entity_alternatives=[("storage", ("bat",), T.ALT, True)],
            parameter_values=values + [("storage", "bat", name, value, T.ALT) for name, value in bat_values.items()])
        assert not errors, errors
        db.commit_session("nested solves and a built-in storage")
    if before_run is not None:
        before_run(url)
    with contextlib.redirect_stdout(io.StringIO()):
        steps = run_chain_from_db(url, T.SCENARIO, work_folder=tmp_path / "work", keep_solutions=True)
    assert steps
    for step in steps.values():
        assert step.solution is not None and step.solution.optimal
    return steps


_BLENDED = "bind_within_period_blended_weights"


def test_rp_plan_storage_that_cannot_be_handed_is_an_error(tmp_path):
    """``inv`` on representative periods hands p1 to ``disp``: the plain-binding tank (no chronological level) and
    the fix_usage storage (the plan is a level) stop the run before ``inv`` is solved; the error names the solve,
    the lower solve and each storage (sorted, the built-in one by its own name) with what to change."""
    with pytest.raises(FlexToolConfigError) as exc:
        _run_nested(tmp_path, tank={"storage_binding_method": "bind_within_period",
                                    "storage_nested_method": "fix_quantity"},
                    bat={"storage_binding_method": _BLENDED, "storage_nested_method": "fix_usage"})
    message = str(exc.value)
    assert message.startswith(
        "Solve 'inv' uses representative periods and hands its storage plan to 'disp' (plans_to_lower_solve_periods), "
        "but cannot hand it for: bat (fix_usage: not handed from representative periods, use fix_quantity or "
        "follow_quantity); tank (fix_quantity with storage_binding_method bind_within_period: no chronological level "
        "on representative periods, use a *_blended_weights method)."), message
    assert "|state" not in message


def test_an_upgraded_default_of_fix_usage_stops_a_plan_from_representative_periods(tmp_path):
    """Both storages without a value, in a database of version 89 with the default *fix_usage*, which a run ignored: the
    upgrade writes it on them, and the run stops.  With *fix_nothing* on both it runs."""
    def upgrade(url: str) -> None:
        upgrade_from_89(url, {("storage", "storage_nested_method"): "fix_usage"})

    def upgrade_and_switch_off(url: str) -> None:
        from flextool.update_flextool.db_handle import open_database_mapping

        upgrade(url)
        value, kind = api.to_database("fix_nothing")
        with open_database_mapping(url) as db:
            rows = db.find_parameter_values(entity_class_name="storage", parameter_definition_name="storage_nested_method")
            assert sorted((pv["entity_byname"][0], pv["parsed_value"]) for pv in rows) == [
                ("bat", "fix_usage"), ("tank", "fix_usage")]
            for pv in rows:
                db.update_parameter_value(id=pv["id"], value=value, type=kind)
            db.commit_session("the old behaviour")

    blended = {"storage_binding_method": _BLENDED}
    with pytest.raises(FlexToolConfigError, match=r"cannot hand it for: bat \(fix_usage: .*\); tank \(fix_usage: "):
        _run_nested(tmp_path / "stops", tank=blended, bat=blended, before_run=upgrade)
    steps = _run_nested(tmp_path / "runs", tank=blended, bat=blended, before_run=upgrade_and_switch_off)
    assert "inv" in steps and any(name.startswith("disp") for name in steps)


def test_rp_plan_on_another_timeline_is_an_error(tmp_path):
    """The plan is placed by its timeline steps: ``disp`` on a second timeline in p1 is refused."""
    with pytest.raises(FlexToolConfigError, match="the plan is on timeline tl and 'disp' uses timeline tl2"):
        _run_nested(tmp_path, tank={"storage_binding_method": _BLENDED, "storage_nested_method": "fix_quantity"},
                    bat={"storage_binding_method": _BLENDED, "storage_nested_method": "fix_nothing"},
                    other_timeline=True)


@pytest.mark.parametrize("case", ["with_plans", "fix_nothing", "no_plans", "no_rp"])
def test_rp_hand_off_that_sl1_follows_runs(tmp_path, case):
    """What the narrowed guard lets through (every solve optimal): both storages blended with fix_quantity and
    follow_quantity (the level plan); a plain-binding storage that ``inv`` hands nothing for (fix_nothing, where no storage
    of the model is blended or has a plan, or fix_usage and ``inv`` without plans_to_lower_solve_periods); and ``inv`` on the
    chronological timeset ``coarse``, whose plain-binding fix_usage storage it hands as before."""
    if case == "with_plans":
        tank = {"storage_binding_method": _BLENDED, "storage_nested_method": "fix_quantity"}
        bat = {"storage_binding_method": _BLENDED, "storage_nested_method": "follow_quantity"}
    else:
        tank = bat = {"storage_binding_method": "bind_within_period",
                      "storage_nested_method": "fix_nothing" if case == "fix_nothing" else "fix_usage"}
    steps = _run_nested(tmp_path, tank=tank, bat=bat, timeset="coarse" if case == "no_rp" else "rp",
                        plans=case != "no_plans")
    assert any(str(name).startswith("disp") for name in steps), list(steps)
