"""Rolling solves inside rolling solves: which time steps each roll of the contained solve gets, and that the run
realizes every hour once and carries the state over every edge.

The tree tests expand the solves of one database (periods p1 and p2 of 8 one-hour steps h1..h8) without solving.  A
contained solve gets the time steps that the roll above it realizes.  Before, the contained solve of the first roll of
a rolling solve started at its own first step, and it lasted for the jump of the solve above, however long the roll was.
"""
from __future__ import annotations

import logging

import polars as pl
import pytest

from flextool.engine.input._db_loader import FlexToolRunner
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.solve._recursive_solve import ParentSolveInfo, RecursiveSolveBuilder
from tests.db_utils import b64, b64_map, new_db
from tests.engine._unit_db import inactive, make_db, utf8

P1, BOTH = ("p1",), ("p1", "p2")
HOURS = [f"h{i}" for i in range(1, 9)]
#: ``{timeset: {first step of a block: steps}}``; a solve with ``new_stepduration`` has a timeset of its own.
TIMESETS = {"day": {"h1": 8.0}, "first": {"h1": 4.0}, "second": {"h5": 4.0}, "late": {"h3": 6.0}, "coarse": {"h1": 8.0},
            "blocks": {"h5": 2.0, "h1": 2.0}}


def rolling(jump: float, horizon: float | None = None, **more) -> dict:
    return {"solve_mode": "rolling_window", "rolling_solve_jump": float(jump),
            "rolling_solve_horizon": float(horizon or jump), **more}


def _tree(tmp_path, solves: dict[str, dict], top: tuple[str, ...]):
    """``(sub-solves, {sub-solve: its steps}, {sub-solve: the steps it realizes})`` of *top* and what they contain, in run
    order.  A solve is its parameters, with ``periods`` (p1) and ``timeset`` (day); the one that ``contains`` none realizes."""
    entities = [["model", "m"], ["timeline", "tl"]] + [["timeset", ts] for ts in TIMESETS] + [["solve", s] for s in solves]
    values = [["model", "m", "solves", b64(list(top))],
              ["timeline", "tl", "timestep_duration", b64_map(dict.fromkeys(HOURS, 1.0), "time")]]
    for name, blocks in TIMESETS.items():
        values += [["timeset", name, "timeline", b64("tl")],
                   ["timeset", name, "timeset_duration", b64_map(blocks, "time")]]
    for name, given in solves.items():
        parameters = dict(given)
        periods, timeset = parameters.pop("periods", P1), parameters.pop("timeset", "day")
        inner = parameters.pop("contains", None)
        role = {"realized_periods": list(periods)} if inner is None else {
            "plans_to_lower_solve_periods": list(periods), "contains_solves": [inner]}
        values += [["solve", name, "period_timeset", b64_map(dict.fromkeys(periods, timeset))]]
        values += [["solve", name, p, b64(v)] for p, v in {"solve_mode": "single_solve", **parameters, **role}.items()]
    url = new_db(tmp_path / "tree.sqlite", alternatives=[["a", ""]], entities=[[*e, None] for e in entities],
                 parameter_values=[[*v, "a"] for v in values], scenarios=[["s", False, ""]],
                 scenario_alternatives=[["s", "a", None]])
    builder = RecursiveSolveBuilder(FlexToolRunner(input_db_url=url, scenario_name="s", work_folder=tmp_path).state)
    order, active, realized = [], {}, {}
    for solve in top:
        result = builder.define_solve_recursive(solve, ParentSolveInfo(None, None))
        order += result.solves
        active |= {name: result.active_time_lists[name] for name in result.solves}
        realized |= {name: result.realized_time_lists[name] for name in result.solves}
    return order, active, realized


def _windows(time_lists: dict, solve: str = "dp") -> list[str]:
    """The windows of the rolls of *solve* in run order: ``h1-h2``, over two periods ``p1:h7-h8 p2:h1-h4``."""
    out = []
    for name, periods in time_lists.items():
        if name == solve or name.startswith(f"{solve}_"):
            parts = {p: f"{steps[0].timestep}-{steps[-1].timestep}" for p, steps in periods.items()}
            assert all([s.timestep for s in steps] == HOURS[steps[0].index:steps[-1].index + 1] for steps in periods.values())
            out.append(parts["p1"] if list(parts) == ["p1"] else " ".join(f"{p}:{w}" for p, w in parts.items()))
    return out


EVERY_HOUR = [f"{h}-{h}" for h in HOURS]


@pytest.mark.parametrize(("solves", "top", "realized"), [
    pytest.param({"st": rolling(4, contains="dp"), "dp": rolling(2)}, ("st",),
                 ["h1-h2", "h3-h4", "h5-h6", "h7-h8"], id="two_levels"),
    # Before: h1-h2 again in place of h5-h6.
    pytest.param({"a": rolling(4, contains="st"), "st": rolling(2, contains="dp"), "dp": rolling(1)}, ("a",),
                 EVERY_HOUR, id="three_levels"),
    pytest.param({"s1": rolling(2, contains="dp", timeset="first"), "s2": rolling(2, contains="dp", timeset="second"),
                  "dp": rolling(1)}, ("s1", "s2"), EVERY_HOUR, id="a_storage_solve_for_each_half"),
    # A roll that the end of the roll above cuts is shorter than its jump.  Before: the solve below went on for a jump.
    pytest.param({"a": rolling(4, contains="st"), "st": rolling(3, contains="dp"), "dp": rolling(2)}, ("a",),
                 ["h1-h2", "h3-h3", "h4-h4", "h5-h6", "h7-h7", "h8-h8"], id="jumps_that_do_not_divide"),
    pytest.param({"st": rolling(2, contains="dp", rolling_duration=5.0), "dp": rolling(1)}, ("st",),
                 EVERY_HOUR[:5], id="rolling_duration_of_the_storage_solve"),
    # Steps of 2 h and a jump of 3 h: the rolls realize 4, 2 and 2 h.  Before: 3 h below each, without h4.
    pytest.param({"st": rolling(3, contains="dp", timeset="coarse", new_stepduration=2.0), "dp": rolling(2)}, ("st",),
                 ["h1-h2", "h3-h4", "h5-h6", "h7-h8"], id="jump_between_two_steps"),
    # What the storage solve does not have (h1, h2) nobody dispatches; before it was h3, h4.
    pytest.param({"st": rolling(2, contains="dp", timeset="late"), "dp": rolling(1)}, ("st",),
                 EVERY_HOUR[2:], id="storage_solve_starts_later"),
    # Nothing below the first storage roll.  Before: h3 and h4 twice.
    pytest.param({"st": rolling(2, contains="dp"), "dp": rolling(1, timeset="late")}, ("st",),
                 EVERY_HOUR[2:], id="dispatch_starts_later"),
    pytest.param({"st": rolling(6, contains="dp", periods=BOTH), "dp": rolling(4, periods=BOTH)}, ("st",),
                 ["h1-h4", "h5-h6", "p1:h7-h8 p2:h1-h2", "p2:h3-h4", "p2:h5-h8"], id="a_storage_roll_over_two_periods"),
    # The storage solve has h1-h4 of each period: its second roll realizes p1 h4 and p2 h1, h2.
    pytest.param({"st": rolling(3, contains="dp", periods=BOTH, timeset="first"), "dp": rolling(3, periods=BOTH)}, ("st",),
                 ["h1-h3", "p1:h4-h4 p2:h1-h2", "p2:h3-h4"], id="a_storage_roll_over_two_shorter_periods"),
    # The hours in the order of the timeset, the later block first; the first storage roll has h5, h6 and h1.
    pytest.param({"st": rolling(3, contains="dp", timeset="blocks"), "dp": rolling(1, timeset="blocks")}, ("st",),
                 ["h5-h5", "h6-h6", "h1-h1", "h2-h2"], id="two_blocks"),
    # Before: "Start point not found".
    pytest.param({"st": rolling(6, contains="dp", periods=BOTH), "dp": rolling(4, periods=("p2",))}, ("st",),
                 ["p2:h1-h4", "p2:h5-h8"], id="dispatch_of_the_second_period"),
    pytest.param({"st": {"contains": "dp"}, "dp": rolling(4, rolling_duration=6.0)}, ("st",),
                 ["h1-h4", "h5-h6"], id="rolling_duration_below_a_single_solve"),
    pytest.param({"st": rolling(8, contains="dp"), "dp": {}}, ("st",), ["h1-h8"], id="single_solve_in_one_roll"),
    # One roll for each period, and the single solve has one of them.
    pytest.param({"st": rolling(8, contains="dp", periods=BOTH), "dp": {"periods": ("p2",)}}, ("st",),
                 ["p2:h1-h8"], id="single_solve_in_one_roll_of_two"),
    pytest.param({"a": rolling(8, contains="st"), "st": {"contains": "dp"}, "dp": rolling(4)}, ("a",),
                 ["h1-h4", "h5-h8"], id="single_solve_between_two_rolling_ones"),
])
def test_each_roll_gets_the_steps_that_the_roll_above_it_realizes(tmp_path, solves, top, realized) -> None:
    order, _active, times = _tree(tmp_path, solves, top)
    assert _windows(times) == realized
    assert len(set(order)) == len(order)


def test_a_look_ahead_ends_with_the_roll_above(tmp_path) -> None:
    """Look-aheads of 2, 1 and 1 h over jumps of 4, 2 and 1 h: a roll plans up to its horizon, a contained one at most to the
    end of what the roll above it realizes."""
    _order, active, realized = _tree(tmp_path, {
        "a": rolling(4, 6, contains="st"), "st": rolling(2, 3, contains="dp"), "dp": rolling(1, 2)}, ("a",))
    assert _windows(active, "a") == ["h1-h6", "h5-h8"]
    assert _windows(active, "st") == ["h1-h3", "h3-h4", "h5-h7", "h7-h8"]
    assert _windows(active) == ["h1-h2", "h2-h2", "h3-h4", "h4-h4", "h5-h6", "h6-h6", "h7-h8", "h8-h8"]
    assert _windows(realized) == EVERY_HOUR


_IN_ROLLS = ("Solve '{0}' is contained in the rolling solve '{1}' and is no rolling solve itself: it would run in more than "
             "one roll of '{1}', each time over all its time steps, and each run would replace the results of the one before. "
             "Give '{0}' solve_mode rolling_window (its rolls then follow the rolls of '{1}'), or give '{1}' solve_mode "
             "single_solve.")


@pytest.mark.parametrize(("solves", "top", "message"), [
    pytest.param({"st": rolling(4, contains="dp"), "dp": {}}, ("st",), _IN_ROLLS.format("dp", "st"), id="dispatch"),
    pytest.param({"a": rolling(4, contains="st"), "st": {"contains": "dp"}, "dp": rolling(2)}, ("a",),
                 _IN_ROLLS.format("st", "a"), id="between_two_rolling_ones"),
    # The second and the third storage roll have p2.
    pytest.param({"st": rolling(6, contains="dp", periods=BOTH), "dp": {"periods": ("p2",)}}, ("st",),
                 _IN_ROLLS.format("dp", "st"), id="one_of_two_periods"),
    pytest.param({"st": rolling(8, contains="dp", periods=BOTH), "dp": {"periods": BOTH}}, ("st",),
                 _IN_ROLLS.format("dp", "st"), id="two_periods"),
    pytest.param({"s1": {"contains": "dp", "timeset": "first"}, "s2": {"contains": "dp", "timeset": "second"}, "dp": {}},
                 ("s1", "s2"),
                 "Solve 'dp' is contained in 's1' and in 's2', and both have period p1. 'dp' is no rolling solve, so it would "
                 "run in each of them as 'dp_p1', and the second run would replace the results of the first. Let each "
                 "containing solve realize a period of its own, or contain a different solve in each.",
                 id="two_containing_solves"),
    # Each containing solve has two of its periods, so it keeps its name in both.
    pytest.param({"s1": {"contains": "dp", "periods": BOTH}, "s2": {"contains": "dp", "periods": ("p3", "p4")},
                  "dp": {"periods": (*BOTH, "p3", "p4")}}, ("s1", "s2"),
                 "Solve 'dp' is contained in 's1' (realizing p1, p2) and in 's2' (realizing p3, p4). 'dp' shares more than "
                 "one of these periods with each of them, so it keeps its name in both and the runs would replace each "
                 "other's results. Let each containing solve realize one period that 'dp' has (it then runs as "
                 "'dp_<period>'), or contain a different solve in each.", id="two_containing_solves_of_two_periods"),
    # mid runs as mid_p1 and mid_p2, which keep all periods of mid; so dp has more than one of them in each.
    pytest.param({"s1": {"contains": "mid"}, "s2": {"contains": "mid", "periods": ("p2",)},
                  "mid": {"contains": "dp", "periods": (*BOTH, "p3")}, "dp": {"periods": (*BOTH, "p3")}}, ("s1", "s2"),
                 "Solve 'dp' is contained in 'mid_p1' (standing for p1, p2, p3) and in 'mid_p2' (standing for p1, p2, p3). "
                 "'dp' shares more than one of these periods with each of them, so it keeps its name in both and the runs "
                 "would replace each other's results. 'mid_p1' is the copy of 'mid' for one period, but it keeps all periods "
                 "of 'mid'. 'mid_p2' is the copy of 'mid' for one period, but it keeps all periods of 'mid'. A single solve "
                 "contained in such a copy is not renamed per period: make 'dp' a rolling_window solve (its rolls get their "
                 "own names), or contain it directly in the solves that realize one period each.",
                 id="below_copies_for_one_period"),
    pytest.param({"st": rolling(4, contains="dp"), "dp": rolling(2, periods=("p2",))}, ("st",),
                 "Solve 'dp' is contained in 'st', but has none of the time steps that 'st' realizes: check the periods "
                 "(period_timeset) and the timesets of both.", id="nothing_in_common"),
])
def test_a_nesting_that_cannot_give_results_is_an_input_error(tmp_path, solves, top, message) -> None:
    """Before, a single solve ran once per storage roll under one name, and the command ended with "The solves finished, but
    writing the results failed"."""
    with pytest.raises(FlexToolConfigError) as err:
        _tree(tmp_path, solves, top)
    assert str(err.value) == message


# ---------------------------------------------------------------------------
# The whole run, with values by hand
#
# west needs 0, 10, 60, 10, 10, 10, 10, 10 MWh in t0001..t0008.  coal_plant is one unit of 100 MW, on or off, at least 50 MW
# and 4 h; its coal costs 20 / 0.4 = 50 CUR/MWh.  The battery (40 MWh, half full, no losses) gives or takes 10 MW.  A
# dispatch roll is one hour, so it uses the energy of the battery first, which is free there.
#
#   t0002, t0003, t0007, t0008: the battery gives 10 MWh; in t0003 the unit starts for the other 50
#   t0004..t0006:               the unit stays on for its 4 h at 50 MW: 10 to west, 10 to the battery, 30 spilled (800 CUR/MWh)
#
# Coal 4 h · 50 MWh · 50 CUR = 10 000, spill 90 MWh · 800 = 72 000: 82 000 CUR in 8 of the 8 760 h of a year, for 5 years.

DEMAND = dict(zip([f"t{i:04d}" for i in range(1, 9)], (0.0, 10.0, 60.0, 10.0, 10.0, 10.0, 10.0, 10.0)))
LEVEL = dict(zip(DEMAND, (20.0, 10.0, 0.0, 10.0, 20.0, 30.0, 20.0, 10.0)))
ONLINE = dict(zip(DEMAND, (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)))
COST = 82_000 * 8760 / 8 * 5


def _run(tmp_path_factory, solves: dict[str, dict], top: list[str], timesets: dict[str, tuple[str, float]]):
    """``(steps, work folder)`` of the model above with *solves*: ``{solve: its parameters}``, ``timeset`` among them."""
    from flextool.engine import run_chain_from_db

    vals = [["model", "flexTool", "solves", b64(top)], inactive("unit", "coal_chp"),
            ["node", "west", "inflow", b64_map({f"t{i:04d}": -DEMAND.get(f"t{i:04d}", 0.0) for i in range(1, 73)}, "time")],
            ["connection", "battery_inverter", "efficiency", b64(1.0)]]
    vals += [["storage", "battery", p, b64(v)] for p, v in (
        ("self_discharge_loss", 0.0), ("unit_size_energy", 40.0), ("storage_state_start", 0.5),
        ("storage_nested_method", "fix_nothing"))]
    vals += [["unit", "coal_plant", p, b64(v)] for p, v in (
        ("existing", 100.0), ("virtual_unitsize", 100.0), ("startup_method", "integer"),
        ("conversion_method", "min_load_efficiency"), ("min_load", 0.5), ("efficiency_at_min_load", 0.4),
        ("minimum_time_method", "min_uptime"), ("min_uptime", 4.0))]
    entities = [["timeset", ts, None] for ts in timesets] + [["solve", s, None] for s in solves]
    for ts, (first, hours) in timesets.items():
        vals += [["timeset", ts, "timeline", b64("y2020")],
                 ["timeset", ts, "timeset_duration", b64_map({first: hours}, "time")]]
    for name, given in solves.items():
        parameters = {"years_represented": None, **given}
        vals += [["solve", name, "period_timeset", b64_map({"p2020": parameters.pop("timeset", "all")})],
                 ["solve", name, "years_represented", b64_map({"p2020": 5.0})]]
        del parameters["years_represented"]
        inner = parameters.pop("contains", None)
        parameters |= {"realized_periods": ["p2020"]} if inner is None else {
            "plans_to_lower_solve_periods": ["p2020"], "contains_solves": [inner]}
        vals += [["solve", name, p, b64(v)] for p, v in parameters.items()]
    url, scenario = make_db(tmp_path_factory, alt="rolls", values=vals, entities=entities,
                            base_chain=["init", "west", "coal", "battery", "bind_battery_forward"])
    work = tmp_path_factory.mktemp("rolls_w")
    return run_chain_from_db(url, scenario, work_folder=work, keep_solutions=True), work


def _realized_hours(work) -> list[str]:
    """The hours of the dispatch in the result files, one entry for each time that a file has them."""
    return sorted(pl.concat([pl.read_parquet(f).select(pl.col("time").cast(pl.Utf8))
                             for f in (work / "output_raw").glob("v_flow__*.parquet")])["time"].to_list())


@pytest.mark.solver
@pytest.mark.parametrize(("solves", "top"), [
    pytest.param({"st": rolling(4, contains="dp"), "dp": rolling(1)}, ["st"], id="two_levels"),
    pytest.param({"a": rolling(4, contains="st"), "st": rolling(2, contains="dp"), "dp": rolling(1)}, ["a"],
                 id="three_levels"),
    pytest.param({"s1": rolling(2, contains="dp", timeset="first"), "s2": rolling(2, contains="dp", timeset="second"),
                  "dp": rolling(1)}, ["s1", "s2"], id="a_storage_solve_for_each_half"),
])
def test_the_dispatch_goes_on_over_every_edge(tmp_path_factory, solves, top) -> None:
    """Every hour is realized once and starts from the hour before it, whatever rolls end there: the level of the battery,
    the unit online and the 4 h that it has to stay on, and so the cost is that of two levels.

    In 4.8.1 the dispatch rolls of the second storage roll had the names of the first one's.  With names of their own, the
    dispatch under the first roll of the second half still began at t0001: t0005 and t0006 were missing with three levels and
    with two storage solves."""
    steps, work = _run(tmp_path_factory, solves, top,
                       {"all": ("t0001", 8.0), "first": ("t0001", 4.0), "second": ("t0005", 4.0)})
    dispatch = {name: step for name, step in steps.items() if name.startswith("dp")}
    assert list(dispatch) == [f"dp_p2020_roll_{k}" for k in range(8)]
    assert _realized_hours(work) == list(DEMAND)
    level, online = {}, {}
    for step in dispatch.values():
        state = utf8(step.solution.value("v_state")).filter(pl.col("n") == "battery")
        level.update({t: 40.0 * value for t, value in state.select("t", "value").iter_rows()})
        online.update(utf8(step.solution.value("v_online_integer")).select("t", "value").iter_rows())
    assert level == pytest.approx(LEVEL, abs=1e-6)
    assert online == pytest.approx(ONLINE, abs=1e-6)
    assert sum(step.solution.obj for step in dispatch.values()) == pytest.approx(COST)


@pytest.mark.solver
def test_hours_that_no_solve_realizes_are_in_the_log(tmp_path_factory, caplog) -> None:
    """The storage solve starts at t0003, so nobody dispatches t0001 and t0002: the run says so."""
    solves = {"st": rolling(2, contains="dp", timeset="late"), "dp": rolling(1)}
    with caplog.at_level(logging.WARNING, logger="flextool.warnings"):
        _steps, work = _run(tmp_path_factory, solves, ["st"], {"all": ("t0001", 4.0), "late": ("t0003", 2.0)})
    assert _realized_hours(work) == ["t0003", "t0004"]
    assert [r.getMessage() for r in caplog.records if "W-0560" in r.getMessage()] == [
        "Warning: the results lack 2 time steps of solve 'dp' (1 period) [W-0560]"]
