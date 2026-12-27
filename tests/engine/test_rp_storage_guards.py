"""Configuration guards and warnings of storage in solves on representative periods.

* A rolling_window solve on representative periods stops with a configuration error (rolling over representative
  periods is not supported; before, its *_blended_weights nodes bound forward only).
* A plain bind_within_solve / bind_within_period / bind_intraperiod_blocks node in a solve on representative
  periods runs with a warning (owner decision 2026-11-19; before a configuration error): the level moves from one
  representative period into the next without their weights while the flows count with them.  That is reasonable
  with equal weights or storage whose inflow timing does not matter; with unequal weights and a timed inflow, as in
  the reproduction below, energy charged in a period of low weight serves one of high weight.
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
import io

import polars as pl
import pytest
import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine import test_rolling_storage_scopes as T
from tests.engine._unit_db import utf8
from tests.update_flextool._rerun import upgrade_from_89

LOAD_B = {t: 5.0 for t in ("t09", "t10", "t11", "t12")}
GEN_A = {t: 1.0 for t in ("t01", "t02", "t03", "t04")}
WEIGHTS = {"t01": ("t01", 1.0), "t05": ("t09", 1.0), "t09": ("t09", 1.0), "t13": ("t09", 1.0)}


def _rp_solve(**extra) -> dict:
    return {"solve_mode": "single_solve", "period_timeset": T.tmap({"p1": "rp"}, "period"),
            "years_represented": T.tmap({"p1": 1.0}, "period"), "realized_periods": T.arr(["p1"]), **extra}


def _run_rp(tmp_path, method: str, solve: dict | None = None, out: list | None = None) -> dict:
    """The tank model on the representative periods A and B, the tank on ``method`` with a free start.  The
    printed output is appended to ``out``."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_handle import open_database_mapping

    tmp_path.mkdir(parents=True, exist_ok=True)
    url = T.build_db(tmp_path, {"rp_solve": solve or _rp_solve()}, top=["rp_solve"],
                     tank={"storage_binding_method": method, "storage_start_end_method": "fix_nothing"},
                     load=LOAD_B, gen=GEN_A, timesets={"rp": {"t01": 4.0, "t09": 4.0}})
    rpw = api.Map(list(WEIGHTS), [api.Map([rep], [w], index_name="representative_period")
                                  for rep, w in WEIGHTS.values()], index_name="base_period")
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(db, parameter_values=[
            ("timeset", "rp", "representative_period_weights", rpw, T.ALT)])
        assert not errors, errors
        db.commit_session("rp weights")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        steps = run_chain_from_db(url, T.SCENARIO, work_folder=tmp_path / "work", keep_solutions=True)
    if out is not None:
        out.append(buf.getvalue())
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


BLENDED = {"bind_within_solve": "bind_within_solve_blended_weights",
           "bind_within_period": "bind_within_period_blended_weights",
           "bind_intraperiod_blocks": "bind_within_period_blended_weights"}


@pytest.mark.parametrize("method", list(BLENDED))
def test_plain_cycle_on_representative_periods_warns_and_moves_energy_unweighted(tmp_path, coded_log, method):
    """The documented warning case (battery investigation, variant C): the plain cycle runs v_state from A's last
    step into B's first step unweighted, so the 20 MWh charged once in A (weight 1) serve the load of B in all three
    base periods it stands for: weighted, the solve delivers three times what it charged (the timestep weights are
    the representative weights × blocks / base periods: 0.5 for A, 1.5 for B), and leaves no load unserved.  The
    run solves and prints one warning line naming the node and the blended variant.  The blended variant links A
    and B by their weights on the base-period chain: what the tank delivers is at most what it was charged with,
    and it prints no such warning."""
    out: list = []
    plain = _run_rp(tmp_path / "plain", method, out=out)["rp_solve"]
    charged, delivered = _weighted_mwh(plain, "gen"), _weighted_mwh(plain, "dis")
    assert charged == pytest.approx(0.5 * 20.0, abs=1e-6)
    assert delivered == pytest.approx(1.5 * 20.0, abs=1e-6)
    log = coded_log()
    assert [ln for ln in log.splitlines() if ln.endswith("[W-0539]")] == [
        "Warning: storage in 'rp_solve' cycles over representative periods unweighted ('tank') [W-0539]"], log
    assert f"W-0539 tank: {method} on representative timeset(s) rp; {BLENDED[method]} weights the transfer" in log
    blended = _run_rp(tmp_path / "blended", BLENDED[method], out=out)["rp_solve"]
    assert "W-0539" not in coded_log()
    assert _weighted_mwh(blended, "dis") <= _weighted_mwh(blended, "gen") + 1e-6
    assert blended.solution.obj > plain.solution.obj


@pytest.mark.parametrize("method", ["bind_within_timeblock", "bind_within_solve_blended_weights",
                                    "bind_within_period_blended_weights"])
def test_weighted_or_per_period_cycles_run(tmp_path, method):
    """bind_within_timeblock cycles within each representative period (one timeset block each), so energy is not
    carried between them; the blended variants carry it by the weights."""
    step = _run_rp(tmp_path, method)["rp_solve"]
    assert _weighted_mwh(step, "dis") <= _weighted_mwh(step, "gen") + 1e-6


def test_rolling_solve_on_representative_periods_is_an_error(tmp_path):
    rolling = _rp_solve(solve_mode="rolling_window", rolling_solve_jump=8.0, rolling_solve_horizon=12.0)
    with pytest.raises(FlexToolConfigError) as exc:
        _run_rp(tmp_path, "bind_within_solve_blended_weights", rolling)
    assert ("Solve 'rp_solve' is a rolling_window solve on representative periods (timeset(s) rp have "
            "representative_period_weights): rolling over representative periods is not supported.") in str(exc.value)


@pytest.mark.parametrize("penalty_method", ["off", "regular"])
def test_storage_slack_beside_a_hard_balance_is_warned_once(tmp_path, coded_log, penalty_method):
    """The tank (balance slack on) feeds ``load`` through ``dis``: with penalty_method off on ``load`` the tank's
    slack can serve the load at the tank's penalty, one warning line for the rolling solve (its four rolls) names
    how many storage nodes and the first pair."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_handle import open_database_mapping

    solve = {"solve_mode": "rolling_window", "rolling_solve_jump": 4.0, "rolling_solve_horizon": 8.0,
             "rolling_duration": 16.0, "period_timeset": T.tmap({"p1": "full"}, "period"),
             "years_represented": T.tmap({"p1": 1.0}, "period"), "realized_periods": T.arr(["p1"])}
    url = T.build_db(tmp_path, {"st": solve}, top=["st"], tank={}, load={t: 5.0 for t in ("t05", "t06")},
                     gen={t: 1.0 for t in ("t01", "t02")})
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(db, parameter_values=[
            ("node", "load", "penalty_method", penalty_method, T.ALT)])
        assert not errors, errors
        db.commit_session("penalty method")
    run_chain_from_db(url, T.SCENARIO, work_folder=tmp_path / "work", keep_solutions=True)
    log = coded_log()
    hits = [line for line in log.splitlines() if line.endswith("[W-0537]")]
    if penalty_method == "regular":
        assert hits == []
        return
    assert hits == ["Warning: storage slack in solve 'st' can bypass a linked hard balance ('tank') [W-0537]"], log
    assert "W-0537 tank: linked to penalty_method off node(s) load" in log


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
                     tank={"storage_start_end_method": "fix_nothing", **tank},
                     load=LOAD_B, gen=GEN_A, timesets={"rp": {"t01": 4.0, "t09": 4.0}})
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


@pytest.mark.parametrize("case", ["blended_plans", "fix_nothing", "no_plans", "no_rp"])
def test_rp_hand_off_that_sl1_follows_runs(tmp_path, case):
    """What the narrowed guard lets through (every solve optimal): both storages blended with fix_quantity and
    follow_quantity (the level plan); a plain-binding fix_usage storage that ``inv`` hands nothing for (fix_nothing,
    or ``inv`` without plans_to_lower_solve_periods); and ``inv`` on the chronological timeset ``coarse``, whose
    plain-binding fix_usage storage it hands as before."""
    if case == "blended_plans":
        tank = {"storage_binding_method": _BLENDED, "storage_nested_method": "fix_quantity"}
        bat = {"storage_binding_method": _BLENDED, "storage_nested_method": "follow_quantity"}
    else:
        method = "fix_nothing" if case == "fix_nothing" else "fix_usage"
        tank = {"storage_binding_method": "bind_within_period", "storage_nested_method": method}
        bat = {"storage_binding_method": "bind_within_period", "storage_nested_method": method}
    steps = _run_nested(tmp_path, tank=tank, bat=bat, timeset="coarse" if case == "no_rp" else "rp",
                        plans=case != "no_plans")
    assert any(str(name).startswith("disp") for name in steps), list(steps)
