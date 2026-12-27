"""A nested fix_quantity / fix_usage holds at the end of every period of the lower solve (item 151), end to end.

Database: ``tests.json`` chain init / west / coal / battery / bind_battery_forward plus an override alternative.
A storage solve ``st`` (single solve, hourly) over p2020 (timeset ``tsA``: t0001-t0002) and p2025 (``tsB``:
t0003-t0004) contains a dispatch solve ``dp`` over the same steps.  west needs 10 MWh at t0002 and nothing else
(inflow 0 elsewhere); coal_plant costs 20 / 0.4 = 50 CUR/MWh; the battery (node ``battery``, 20 MWh, starts full
with fix_start, no self-discharge, bind_forward_only) reaches west through ``battery_inverter`` (10 MW, efficiency
1).  The battery's energy is free, so the storage solve serves t0002 from it: it uses 10 MWh in p2020 and nothing
in p2025, and its level is 20 - 10 = 10 MWh at the end of p2020 (t0002) and of p2025 (t0004).

Before, the lower solve was fixed or capped only at the end of its last period (p2025).
"""
from __future__ import annotations

from pathlib import Path

import pytest
from spinedb_api import to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.reset_defaults import reset_database
from tests.db_utils import b64_map
from tests.engine._lp_rows import row_bounds
from tests.engine._unit_db import b64, build, inactive, make_db, run, utf8
from tests.update_flextool._rerun import upgrade_from_89

pytestmark = pytest.mark.solver

_CHAIN = ["init", "west", "coal", "battery", "bind_battery_forward"]


def _values(method: str, *, rolling: bool = False, plans=("p2020", "p2025"), start: str = "fix_start") -> list:
    periods = b64_map({"p2020": "tsA", "p2025": "tsB"}, "period")
    vals = [["model", "flexTool", "solves", b64(["st"])],
            ["timeset", "tsA", "timeline", b64("y2020")], ["timeset", "tsA", "timeset_duration",
                                                          b64_map({"t0001": 2.0}, "time")],
            ["timeset", "tsB", "timeline", b64("y2020")], ["timeset", "tsB", "timeset_duration",
                                                          b64_map({"t0003": 2.0}, "time")],
            ["node", "west", "inflow", b64_map({f"t{i:04d}": (-10.0 if i == 2 else 0.0) for i in range(1, 73)},
                                            "time")],
            ["connection", "battery_inverter", "efficiency", b64(1.0)],
            ["storage", "battery", "self_discharge_loss", b64(0.0)],
            ["storage", "battery", "unit_size_energy", b64(20.0)],
            ["storage", "battery", "storage_start_end_method", b64(start)],
            ["storage", "battery", "storage_state_start", b64(1.0)],
            ["storage", "battery", "storage_nested_method", b64(method)]]
    for solve in ("st", "dp"):
        vals += [["solve", solve, "solve_mode", b64("single_solve")],
                 ["solve", solve, "period_timeset", periods],
                 ["solve", solve, "realized_periods", b64(["p2020", "p2025"])],
                 ["solve", solve, "years_represented", b64_map({"p2020": 5.0, "p2025": 5.0}, "period")]]
    vals += [["solve", "st", "contains_solves", b64("dp")],
             ["solve", "st", "plans_to_lower_solve_periods", b64(list(plans))]]
    if rolling:
        vals = [v for v in vals if not (v[1] == "dp" and v[2] == "solve_mode")]
        vals += [["solve", "dp", "solve_mode", b64("rolling_window")],
                 ["solve", "dp", "rolling_solve_horizon", b64(3.0)], ["solve", "dp", "rolling_solve_jump", b64(2.0)]]
    return vals


_ENTITIES = [["timeset", "tsA", None], ["timeset", "tsB", None], ["solve", "st", None], ["solve", "dp", None]]


def _steps(tmp_path_factory, alt: str, **kw) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, values=_values(**kw), base_chain=_CHAIN, entities=_ENTITIES)
    return run(tmp_path_factory, url, scen)


def _rows(step, family: str) -> dict[str, tuple[float, float]]:
    return row_bounds(build(step.flex_data), family, "battery,")


def test_fix_quantity_at_every_period_end(tmp_path_factory) -> None:
    steps = _steps(tmp_path_factory, "nse_q", method="fix_quantity")
    rows = _rows(steps["dp"], "node_balance_fix_quantity_eq_lower")
    assert rows == {"node_balance_fix_quantity_eq_lower[battery,p2020,t0002]": (pytest.approx(10.0),) * 2,
                    "node_balance_fix_quantity_eq_lower[battery,p2025,t0004]": (pytest.approx(10.0),) * 2}


def test_fix_usage_in_every_period(tmp_path_factory) -> None:
    steps = _steps(tmp_path_factory, "nse_u", method="fix_usage")
    caps = {k: hi for k, (_lo, hi) in _rows(steps["dp"], "node_storage_usage_fix_le").items()}
    assert caps == {"node_storage_usage_fix_le[battery,p2020,t0002]": pytest.approx(10.0),
                    "node_storage_usage_fix_le[battery,p2025,t0004]": pytest.approx(0.0, abs=1e-9)}


def test_an_upgraded_default_of_fix_usage_caps_the_storage(tmp_path_factory) -> None:
    """The battery without a value, in a database of version 89 whose default is *fix_usage*, as an old copy of the
    howto_stochastics example has it.  A run ignored that default; the upgrade writes it on the battery."""
    values = [v for v in _values("fix_usage") if v[2] != "storage_nested_method"]
    url, scen = make_db(tmp_path_factory, alt="nse_old", values=values, base_chain=_CHAIN, entities=_ENTITIES)
    upgrade_from_89(url, {("storage", "storage_nested_method"): "fix_usage"})
    caps = {k: hi for k, (_lo, hi) in _rows(run(tmp_path_factory, url, scen)["dp"], "node_storage_usage_fix_le").items()}
    assert caps == {"node_storage_usage_fix_le[battery,p2020,t0002]": pytest.approx(10.0),
                    "node_storage_usage_fix_le[battery,p2025,t0004]": pytest.approx(0.0, abs=1e-9)}


def test_the_command_writes_a_default_of_fix_usage_on_the_storage(tmp_path_factory) -> None:
    """As the upgrade does, for a database of this version whose default was set to *fix_usage*."""
    values = [v for v in _values("fix_usage") if v[2] != "storage_nested_method"]
    url, scen = make_db(tmp_path_factory, alt="nse_reset", values=values, base_chain=_CHAIN, entities=_ENTITIES)
    with open_database_mapping(url) as db:
        raw, kind = to_database("fix_usage")
        pdef = db.get_item("parameter_definition", entity_class_name="storage", name="storage_nested_method")
        db.update_parameter_definition(id=pdef["id"], default_value=raw, default_type=kind)
        db.commit_session("changed")
    outcome = reset_database(Path(url.removeprefix("sqlite:///")))
    assert outcome.staged.can_change
    caps = {k: hi for k, (_lo, hi) in _rows(run(tmp_path_factory, url, scen)["dp"], "node_storage_usage_fix_le").items()}
    assert caps == {"node_storage_usage_fix_le[battery,p2020,t0002]": pytest.approx(10.0),
                    "node_storage_usage_fix_le[battery,p2025,t0004]": pytest.approx(0.0, abs=1e-9)}


_NO_LOSSES = "no_losses_no_variable_cost"


@pytest.mark.parametrize("battery", [
    pytest.param(("regular", "west", "battery"), id="regular", marks=pytest.mark.nightly_heavy),
    pytest.param((_NO_LOSSES, "west", "battery"), id="lossless"),
    pytest.param((_NO_LOSSES, "battery", "west"), id="lossless_from_the_battery"),
    pytest.param(None, id="built_in")])
def test_fix_usage_counts_charge_and_discharge(tmp_path_factory, battery) -> None:
    """The planned usage is discharge less charge, also where one variable is both: over a lossless connection written
    either way, and for a storage with *round_trip_simultaneous_allowed* and efficiency 1.

    west needs 10 MWh at t0002 and 15 at t0004; coal runs at t0001 and t0003 only.  So the full battery of 20 MWh gives 10,
    takes 5 at t0003 and gives 15.  Rolls of 3 h (jump 2 h): roll 0 may use 10 by the end of p2020 and must have taken 5 by
    t0003, roll 1 may use −5 + 15 = 10.  Every solve buys the 5 MWh at 50 CUR/MWh, in one of the two hours of p2025, so for
    4 380 h a year over 5 years: 5 475 000.  Before: caps 0, −5, −5 or 10, 0, 15."""
    vals = [v for v in _values("fix_usage", rolling=True) if v[0] != "connection" and v[2] != "inflow"]
    off = {f"t{i:04d}": float(i not in (2, 4)) for i in range(1, 73)}
    vals += [["node", "west", "inflow", b64_map({t: {"t0002": -10.0, "t0004": -15.0}.get(t, 0.0) for t in off}, "time")],
             ["unit", "coal_plant", "availability", b64_map(off, "time")]]
    chain, ents = _CHAIN, list(_ENTITIES)
    if battery is None:
        chain, state = ["init", "west", "coal", "battery_round_trip"], "battery_built_in|state"
        vals = [[c, "battery_built_in", *rest] if c == "storage" else [c, e, *rest] for c, e, *rest in vals]
        vals += [["storage", "battery_built_in", p, b64(v)] for p, v in (
            ("storage_method", "round_trip_simultaneous_allowed"), ("efficiency", 1.0), ("unit_size_flow", 20.0),
            ("storage_binding_method", "bind_forward_only"))]
    else:
        (method, *nodes), state = battery, "battery"
        ents += [["connection", "line", None], ["connection__node__node", ["line", *nodes], None]]
        vals += [inactive("connection", "battery_inverter"), ["connection", "line", "transfer_method", b64(method)],
                 ["connection", "line", "existing", b64(20.0)], ["connection", "line", "efficiency", b64(1.0)]]
    url, scen = make_db(tmp_path_factory, alt="nse_net", values=vals, base_chain=chain, entities=ents)
    steps = run(tmp_path_factory, url, scen)
    caps = {k.split("[")[1].rstrip("]").split(",", 1)[1]: hi for name in ("dp_roll_0", "dp_roll_1") for k, (_lo, hi)
            in row_bounds(build(steps[name].flex_data), "node_storage_usage_fix_le", f"{state},").items()}
    assert caps == pytest.approx({"p2020,t0002": 10.0, "p2025,t0003": -5.0, "p2025,t0004": 10.0})
    assert [s.solution.obj for s in steps.values()] == pytest.approx([5 * 50 * 4380 * 5.0] * 3)


def test_fix_quantity_at_a_period_end_inside_a_roll(tmp_path_factory) -> None:
    """Rolling dispatch, horizon 3 h, jump 2 h: roll 1 (t0001-t0003) is fixed at the end of p2020 (t0002) and at its
    horizon end (p2025 t0003, the storage solve's level there: 10 MWh)."""
    steps = _steps(tmp_path_factory, "nse_qr", method="fix_quantity", rolling=True)
    first = next(s for k, s in steps.items() if k.startswith("dp_roll_"))
    assert utf8(first.flex_data.dt).rows() == [("p2020", "t0001"), ("p2020", "t0002"), ("p2025", "t0003")]
    assert _rows(first, "node_balance_fix_quantity_eq_lower") == {
        "node_balance_fix_quantity_eq_lower[battery,p2020,t0002]": (pytest.approx(10.0),) * 2,
        "node_balance_fix_quantity_eq_lower[battery,p2025,t0003]": (pytest.approx(10.0),) * 2}


def test_only_the_handed_periods_are_fixed(tmp_path_factory) -> None:
    """plans_to_lower_solve_periods p2020 only: the dispatch is fixed at the end of p2020 and not at the end of p2025,
    which the storage solve does not hand down.  (That such a node keeps its horizon-end conditions, e.g. the
    matching end of a free start, is tests/engine/constraints/test_storage_nested_every_period.py: a nested lower
    solve here starts from the upper plan, so it has no free start.)"""
    steps = _steps(tmp_path_factory, "nse_q1", method="fix_quantity", plans=("p2020",))
    assert set(_rows(steps["dp"], "node_balance_fix_quantity_eq_lower")) == {
        "node_balance_fix_quantity_eq_lower[battery,p2020,t0002]"}
    assert all(s.solution.optimal for s in steps.values())


def test_dispatch_rolls_of_one_period_follow_the_rolls_of_the_storage_solve(tmp_path_factory) -> None:
    """One period, p2020 (t0001-t0004): the storage solve rolls by 2 h and contains a dispatch solve that rolls by 1 h.
    west needs 10 MWh at t0002 and at t0004; the battery starts full (20 MWh) and nothing else is free, so the dispatch
    takes both from it: its level is 20, 10, 10 and 0 MWh.  The four dispatch rolls have names of their own and each starts
    from the end of the one before.  Before, the rolls under the second storage roll had the names of those under the first
    and started from a full battery (levels 20 and 10 at t0003 and t0004), and the results had t0003 and t0004 only."""
    import polars as pl

    from flextool.engine import run_chain_from_db

    one = [v for v in _values("fix_nothing") if v[0] != "timeset" and v[2] not in (
        "period_timeset", "realized_periods", "years_represented", "plans_to_lower_solve_periods", "solve_mode", "inflow")]
    vals = one + [["timeset", "tsA", "timeline", b64("y2020")],
                  ["timeset", "tsA", "timeset_duration", b64_map({"t0001": 4.0}, "time")],
                  ["node", "west", "inflow", b64_map({f"t{i:04d}": (-10.0 if i in (2, 4) else 0.0) for i in range(1, 73)}, "time")],
                  ["storage", "battery", "storage_solve_horizon_method", b64("free")],
                  ["solve", "st", "plans_to_lower_solve_periods", b64(["p2020"])]]
    for solve, hours in (("st", 2.0), ("dp", 1.0)):
        vals += [["solve", solve, "solve_mode", b64("rolling_window")], ["solve", solve, "rolling_solve_horizon", b64(hours)],
                 ["solve", solve, "rolling_solve_jump", b64(hours)], ["solve", solve, "period_timeset", b64_map({"p2020": "tsA"})],
                 ["solve", solve, "realized_periods", b64(["p2020"])], ["solve", solve, "years_represented", b64_map({"p2020": 5.0})]]
    url, scen = make_db(tmp_path_factory, alt="nse_rr", values=vals, base_chain=_CHAIN, entities=_ENTITIES)
    work = tmp_path_factory.mktemp("nse_rr_w")
    steps = run_chain_from_db(url, scen, work_folder=work, keep_solutions=True)
    dispatch = [name for name in steps if name.startswith("dp")]
    assert dispatch == [f"dp_p2020_roll_{k}" for k in range(4)]
    level = {}
    for name in dispatch:
        state = utf8(steps[name].solution.value("v_state")).filter(pl.col("n") == "battery")
        level.update({t: value * 20.0 for t, value in state.select("t", "value").iter_rows()})
    assert level == pytest.approx({"t0001": 20.0, "t0002": 10.0, "t0003": 10.0, "t0004": 0.0})
    hours = pl.concat([pl.read_parquet(f).select(pl.col("time").cast(pl.Utf8))
                       for f in (work / "output_raw").glob("v_flow__dp*.parquet")])["time"].to_list()
    assert sorted(hours) == ["t0001", "t0002", "t0003", "t0004"]
