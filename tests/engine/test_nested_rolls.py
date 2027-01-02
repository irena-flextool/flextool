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
from flextool.engine.solve._realized_overlap import unrealized_steps
from flextool.engine.solve._recursive_solve import ParentSolveInfo, RecursiveSolveBuilder
from tests.db_utils import b64, b64_map, new_db
from tests.engine._lp_rows import row_bounds
from tests.engine._unit_db import build, inactive, make_db, utf8

P1, BOTH = ("p1",), ("p1", "p2")
HOURS = [f"h{i}" for i in range(1, 9)]
#: ``{timeset: {first step of a block: steps}}``; a solve with ``new_stepduration`` has a timeset of its own.
TIMESETS = {"day": {"h1": 8.0}, "first": {"h1": 4.0}, "second": {"h5": 4.0}, "late": {"h3": 6.0}, "coarse": {"h1": 8.0},
            "blocks": {"h5": 2.0, "h1": 2.0}}


def rolling(jump: float, horizon: float | None = None, **more) -> dict:
    return {"solve_mode": "rolling_window", "rolling_solve_jump": float(jump),
            "rolling_solve_horizon": float(horizon or jump), **more}


def _tree(tmp_path, solves: dict[str, dict], top: tuple[str, ...]):
    """``(builder, {sub-solve: its steps}, {sub-solve: the steps it realizes})`` of *top* and what they contain, in run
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
    active, realized = {}, {}
    for solve in top:
        result = builder.define_solve_recursive(solve, ParentSolveInfo(None, None))
        assert len({*active, *result.solves}) == len(active) + len(result.solves), "two sub-solves have one name"
        active |= {name: result.active_time_lists[name] for name in result.solves}
        realized |= {name: result.realized_time_lists[name] for name in result.solves}
    builder.check_shared_time()
    return builder, active, realized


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
    # An investment sample, say, over a dispatch of the whole time: one solve that hands down the whole period.
    pytest.param({"st": {"contains": "dp", "timeset": "blocks"}, "dp": rolling(4)}, ("st",),
                 ["h1-h4", "h5-h8"], id="dispatch_of_more_time_than_the_single_solve_has"),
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
    _builder, _active, times = _tree(tmp_path, solves, top)
    assert _windows(times) == realized


def test_a_look_ahead_ends_with_the_roll_above(tmp_path) -> None:
    """Look-aheads of 2, 1 and 1 h over jumps of 4, 2 and 1 h: a roll plans up to its horizon, a contained one at most to the
    end of what the roll above it realizes."""
    _builder, active, realized = _tree(tmp_path, {
        "a": rolling(4, 6, contains="st"), "st": rolling(2, 3, contains="dp"), "dp": rolling(1, 2)}, ("a",))
    assert _windows(active, "a") == ["h1-h6", "h5-h8"]
    assert _windows(active, "st") == ["h1-h3", "h3-h4", "h5-h7", "h7-h8"]
    assert _windows(active) == ["h1-h2", "h2-h2", "h3-h4", "h4-h4", "h5-h6", "h6-h6", "h7-h8", "h8-h8"]
    assert _windows(realized) == EVERY_HOUR


@pytest.mark.parametrize(("solves", "top", "lacks"), [
    pytest.param({"st": rolling(2, contains="dp", rolling_duration=5.0), "dp": rolling(1)}, ("st",), [], id="cut"),
    # The storage solve has h1-h4 only: no duration cuts h5-h8 off.
    pytest.param({"st": rolling(2, contains="dp", timeset="first", rolling_duration=4.0), "dp": rolling(1)}, ("st",),
                 HOURS[4:], id="as_long_as_the_storage_solve"),
    pytest.param({"st": rolling(2, contains="dp", timeset="first", rolling_duration=8760.0), "dp": rolling(1)}, ("st",),
                 HOURS[4:], id="longer_than_the_storage_solve"),
    pytest.param({"st": rolling(2, contains="dp", timeset="first", rolling_duration=2.0), "dp": rolling(1)}, ("st",),
                 HOURS[4:], id="cut_before_the_end_of_the_storage_solve"),
    pytest.param({"s1": rolling(2, contains="dp", rolling_duration=2.0), "s2": rolling(2, contains="dp", timeset="second"),
                  "dp": rolling(1)}, ("s1", "s2"), HOURS[2:4], id="a_later_solve_goes_on"),
])
def test_a_duration_explains_only_the_time_that_it_cuts_off(tmp_path, solves, top, lacks) -> None:
    """What the results lack in the eyes of W-0560.  Before, any ``rolling_duration`` silenced it."""
    assert _missing(tmp_path, solves, top, P1) == ({"p1": lacks} if lacks else {})


def _missing(tmp_path, solves: dict, top: tuple[str, ...], realized_periods: tuple[str, ...]) -> dict[str, list[str]]:
    """``{period: the steps}`` that the results lack of dp, which realizes *realized_periods*."""
    builder, _active, realized = _tree(tmp_path, solves, top)
    complete = {name: name.split("_")[0] for name in realized}
    missing = unrealized_steps(builder.steps_to_run, builder.cut_off, realized, complete,
                               {name: set(realized_periods) if solve == "dp" else set() for name, solve in complete.items()},
                               lambda _period, _step, _duration: None)
    assert missing.keys() <= {"dp"}
    return {period: [step.timestep for step in steps] for period, steps in missing.get("dp", {}).items()}


@pytest.mark.parametrize(("solves", "top", "realized_periods", "lacks"), [
    # Before, a period that no containing solve hands down was not reported.
    pytest.param({"st": rolling(4, contains="dp"), "dp": rolling(2, periods=BOTH)}, ("st",), BOTH, ("p2",), id="rolling"),
    pytest.param({"st": {"contains": "dp"}, "dp": rolling(2, periods=BOTH)}, ("st",), BOTH, ("p2",), id="single"),
    pytest.param({"st": {"contains": "dp"}, "dp": rolling(2, periods=BOTH)}, ("st",), P1, (), id="not_a_realized_period"),
    pytest.param({"s1": {"contains": "dp"}, "s2": {"contains": "dp", "periods": ("p2",)}, "dp": rolling(2, periods=BOTH)},
                 ("s1", "s2"), BOTH, (), id="a_later_solve_has_it"),
    pytest.param({"st": rolling(4, contains="dp", periods=BOTH, rolling_duration=8.0), "dp": rolling(2, periods=BOTH)},
                 ("st",), BOTH, (), id="cut_off_by_a_duration"),
])
def test_a_realized_period_that_nobody_hands_down_is_missing(tmp_path, solves, top, realized_periods, lacks) -> None:
    assert _missing(tmp_path, solves, top, realized_periods) == {period: HOURS for period in lacks}


_IN_ROLLS = ("Solve '{0}' is contained in the rolling solve '{1}' and is no rolling solve itself: it would run in more than "
             "one roll of '{1}', each time over whole periods, and each run would replace the results of the one before. "
             "Give '{0}' solve_mode rolling_window (its rolls then follow the rolls of '{1}'), or give '{1}' solve_mode "
             "single_solve.")


_SAME_TIME = "Solve 'dp' is contained in '{0}' and in '{1}', and both hand down the same time of period {2} to it, but "
_IN_PART = _SAME_TIME + (
    "{3} only a part of the period: the second run would replace the results of the first without continuing from them. Give "
    "both the whole period, leave the period out of one of them, or contain a different solve in each. Two containing solves "
    "can each have a part of a period when both have solve_mode rolling_window and their timesets do not overlap.")
_NOT_IN_ORDER = _SAME_TIME + (
    "they do not follow the time: period {4} would not continue from the last results of period {3}. Put the containing "
    "solves in the order of their periods, and let a solve that has a period again also have the later periods of the solves "
    "before it; or leave the period out of one of them.")


def _above(*periods: tuple[str, ...], **more) -> dict[str, dict]:
    """Storage solves s1, s2, … with these periods over one rolling dispatch of p1 to p3."""
    return {**{f"s{k}": {"contains": "dp", "periods": own, **more} for k, own in enumerate(periods, 1)},
            "dp": rolling(8, periods=("p1", "p2", "p3"))}


@pytest.mark.parametrize("kind", [pytest.param({}, id="single"), pytest.param(rolling(8), id="rolling")])
@pytest.mark.parametrize(("periods", "runs"), [
    pytest.param([("p1", "p2"), ("p2", "p3")], "p1 p2 p2 p3", id="overlap"),
    pytest.param([("p1", "p2"), ("p2",), ("p2", "p3")], "p1 p2 p2 p2 p3", id="three"),
    pytest.param([("p1", "p2", "p3"), ("p2", "p3")], "p1 p2 p3 p2 p3", id="the_later_periods_again"),
    # p3 follows the first p2 until the third solve dispatches it again.
    pytest.param([("p1", "p2", "p3"), ("p2",), ("p3",)], "p1 p2 p3 p2 p3", id="one_after_the_other"),
])
def test_storage_solves_may_share_whole_periods(tmp_path, kind, periods, runs) -> None:
    """The dispatch of a shared period runs again, from its start, below the second solve."""
    solves = _above(*periods, **kind)
    _builder, _active, realized = _tree(tmp_path, solves, tuple(s for s in solves if s != "dp"))
    assert [p for name, held in realized.items() if name.startswith("dp") for p in held] == runs.split()
    assert all([step.timestep for step in steps] == HOURS for name, held in realized.items() if name.startswith("dp")
               for steps in held.values())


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
    # A single solve hands down whole periods, also the half that it does not have; two rolling ones each their own time.
    pytest.param({"s1": {"contains": "dp", "timeset": "first"}, "s2": {"contains": "dp", "timeset": "second"},
                  "dp": rolling(1)}, ("s1", "s2"), _IN_PART.format("s1", "s2", "p1", "'s1' and 's2' have"),
                 id="rolling_dispatch_in_two_single_solves"),
    pytest.param({"s1": rolling(2, contains="dp"), "s2": rolling(2, contains="dp", timeset="late"), "dp": rolling(1)},
                 ("s1", "s2"), _IN_PART.format("s1", "s2", "p1", "'s2' has"),
                 id="rolling_dispatch_in_two_rolling_solves_that_overlap"),
    # The first has p1 whole, but its duration ends in p2.
    pytest.param({"s1": rolling(4, contains="dp", periods=BOTH, rolling_duration=12.0), "s2": {"contains": "dp", "periods": ("p2",)},
                  "dp": rolling(4, periods=BOTH)}, ("s1", "s2"), _IN_PART.format("s1", "s2", "p2", "'s1' has"),
                 id="a_duration_ends_in_the_shared_period"),
    # Whole periods, but the levels of the dispatch would jump: p2 ran before p1 and starts anew also the second time ...
    pytest.param(_above(("p2", "p3"), BOTH), ("s1", "s2"), _NOT_IN_ORDER.format("s1", "s2", "p2", "p1", "p2"),
                 id="shared_period_in_reverse_order"),
    pytest.param(_above(("p2", "p3"), ("p1", "p2", "p3")), ("s1", "s2"), _NOT_IN_ORDER.format("s1", "s2", "p2", "p1", "p2"),
                 id="a_period_before_the_shared_ones"),
    # ... or p3 keeps the results that followed the first p2.
    pytest.param(_above(("p1", "p2", "p3"), ("p2",)), ("s1", "s2"), _NOT_IN_ORDER.format("s1", "s2", "p2", "p2", "p3"),
                 id="the_period_after_the_shared_one_is_not_run_again"),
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
# west needs 0, 10, 60, 10, 10, 10, 10, 10 MWh in t0001..t0008.  coal_plant has units of 100 MW, on or off, at least 50 MW
# and 4 h (100 units, as `existing` counts units here; one is enough); its coal costs 20 / 0.4 = 50 CUR/MWh.  The battery (60 MWh, half full, no losses) gives or takes 10 MW, and a MWh in it
# is worth 200 CUR at the end of a horizon.  Spilling costs 800, not serving 900 CUR/MWh.  A dispatch roll is one hour:
#
#   t0001:               nothing to serve; charging would need the unit, 50 MW of which 40 are spilled
#   t0002, t0007, t0008: the battery gives 10 MWh (worth 2 000 CUR; the unit would spill at least 30 MWh)
#   t0003:               the unit starts, 60 to west and 10 to the battery
#   t0004..t0006:        the unit stays on for its 4 h at 50 MW: 10 to west, 10 to the battery, 30 spilled

HOUR = [f"t{i:04d}" for i in range(1, 73)]
DEMAND = (0.0, 10.0, 60.0, 10.0, 10.0, 10.0, 10.0, 10.0)
LEVEL = (30.0, 20.0, 30.0, 40.0, 50.0, 60.0, 50.0, 40.0)
ONLINE = (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)
COAL = (0.0, 0.0, 70.0, 50.0, 50.0, 50.0, 0.0, 0.0)
BATTERY = {"unit_size_energy": 60.0, "storage_state_start": 0.5, "storage_nested_method": "fix_nothing",
           "storage_solve_horizon_method": "use_reference_price", "storage_state_reference_price": 200.0}
ONE_UNIT = {"existing": 100.0, "virtual_unitsize": 100.0, "startup_method": "integer",
            "conversion_method": "min_load_efficiency", "min_load": 0.5, "efficiency_at_min_load": 0.4,
            "minimum_time_method": "min_uptime", "min_uptime": 4.0}


def _hours(values, rest: float = 0.0) -> list:
    """The packed time series *values* from t0001 on, then *rest*."""
    return b64_map(dict(zip(HOUR, [*values, *[rest] * (len(HOUR) - len(values))])), "time")


def _run(tmp_path_factory, solves: dict[str, dict], top: list[str], timesets: dict[str, tuple[str, float]], *,
         demand=DEMAND, battery: "dict | None" = BATTERY, coal: dict = ONE_UNIT, more: tuple = ()):
    """``(steps, work folder)`` of the model above with *solves*: ``{solve: its parameters}``, ``timeset`` (all; one name or
    ``{period: timeset}``) and ``periods`` (p2020) among them.  *battery* ``None``: the model without it.  *more*: values to add."""
    from flextool.engine import run_chain_from_db

    vals = [["model", "flexTool", "solves", b64(top)], inactive("unit", "coal_chp"),
            ["node", "west", "inflow", _hours([-mwh for mwh in demand])], *more]
    if battery is not None:
        vals += [["connection", "battery_inverter", "efficiency", b64(1.0)], ["storage", "battery", "self_discharge_loss", b64(0.0)]]
        vals += [["storage", "battery", p, b64(v)] for p, v in battery.items()]
    packed = {tuple: _hours, dict: b64_map}
    vals += [["unit", "coal_plant", p, packed.get(type(v), b64)(v)] for p, v in coal.items()]
    entities = [["timeset", ts, None] for ts in timesets] + [["solve", s, None] for s in solves]
    for ts, (first, hours) in timesets.items():
        vals += [["timeset", ts, "timeline", b64("y2020")],
                 ["timeset", ts, "timeset_duration", b64_map({first: hours}, "time")]]
    for name, given in solves.items():
        parameters = {"solve_mode": "single_solve", **given}
        timeset = parameters.pop("timeset", "all")
        timeset = timeset if isinstance(timeset, dict) else dict.fromkeys(parameters.pop("periods", ["p2020"]), timeset)
        periods = list(timeset)
        vals += [["solve", name, "period_timeset", b64_map(timeset)],
                 ["solve", name, "years_represented", b64_map(dict.fromkeys(periods, 5.0))]]
        inner = parameters.pop("contains", None)
        parameters |= {"realized_periods": periods} if inner is None else {
            "plans_to_lower_solve_periods": periods, "contains_solves": [inner] if isinstance(inner, str) else list(inner)}
        vals += [["solve", name, p, b64(v)] for p, v in parameters.items()]
    url, scenario = make_db(tmp_path_factory, alt="rolls", values=vals, entities=entities,
                            base_chain=["init", "west", "coal", *(["battery", "bind_battery_forward"] if battery is not None else [])])
    work = tmp_path_factory.mktemp("rolls_w")
    return run_chain_from_db(url, scenario, work_folder=work, keep_solutions=True), work


def _by_hour(steps: dict, variable: str, unit_size: float = 1.0, **keys) -> list[float]:
    """The values of *variable* (times *unit_size*) in the hours that the dispatch rolls hold, by hour."""
    found: dict[str, float] = {}
    for name, step in steps.items():
        if name.startswith("dp"):
            frame = utf8(step.solution.value(variable)).filter(*(pl.col(k) == v for k, v in keys.items()))
            found.update({t: unit_size * value for t, value in frame.select("t", "value").iter_rows()})
    return [found[t] for t in sorted(found)]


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
    the unit online and the 4 h that it has to stay on, and the coal, as with two levels.

    In 4.8.1 the dispatch rolls of the second storage roll had the names of the first one's.  With names of their own, the
    dispatch under the first roll of the second half still began at t0001: t0005 and t0006 were missing with three levels and
    with two storage solves."""
    steps, work = _run(tmp_path_factory, solves, top,
                       {"all": ("t0001", 8.0), "first": ("t0001", 4.0), "second": ("t0005", 4.0)})
    dispatch = {name: step for name, step in steps.items() if name.startswith("dp")}
    assert list(dispatch) == [f"dp_p2020_roll_{k}" for k in range(8)]
    assert _realized_hours(work) == HOUR[:8]
    assert _by_hour(steps, "v_state", 60.0, n="battery") == pytest.approx(LEVEL, abs=1e-6)
    assert _by_hour(steps, "v_online_integer", p="coal_plant") == pytest.approx(ONLINE, abs=1e-6)
    assert _by_hour(steps, "v_flow", 100.0, p="coal_plant") == pytest.approx(COAL, abs=1e-6)


@pytest.mark.solver
def test_a_shared_period_runs_again_from_the_period_before_it(tmp_path_factory) -> None:
    """Three periods of 8 h with a demand of 60 MWh in the 7th hour and 10 in the others, a battery of 140 MWh, half full.

    The battery serves the first hours, 10 MWh each.  Once it is empty the demand of 10 MWh is not served (9 000 CUR; the unit
    would spill 30 MWh, 24 000).  In the 7th hour the unit starts, 60 to west and 10 to the battery, and it has to stay on in
    the 8th, 10 to each.  So a period adds 20 MWh at its end, and what it starts with shows in its first hours:
    70 MWh in p2020, the 30 left by it in p2025, the 20 left by that in p2030.
    Below the second storage solve p2025 starts from the 30 MWh.  Below the first one it is not dispatched: those results would be
    replaced.  So each of the three periods has its 8 rolls once."""
    steps, _work = _run(tmp_path_factory, {
        "s1": {"contains": "dp", "periods": ["p2020", "p2025"]}, "s2": {"contains": "dp", "periods": ["p2025", "p2030"]},
        "dp": rolling(1, periods=["p2020", "p2025", "p2030"])}, ["s1", "s2"], {"all": ("t0001", 8.0)},
        demand=(10.0,) * 6 + (60.0, 10.0), battery={**BATTERY, "unit_size_energy": 140.0})
    levels = [60.0, 50.0, 40.0, 30.0, 20.0, 10.0, 20.0, 30.0,
              20.0, 10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0,
              10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0]
    online = ([0.0] * 6 + [1.0] * 2) * 3
    dispatch = [step for name, step in steps.items() if name.startswith("dp")]
    assert len(dispatch) == 24

    def last(variable: str, size: float, **keys) -> list[float]:
        found = {}
        for step in dispatch:
            frame = utf8(step.solution.value(variable)).filter(*(pl.col(k) == v for k, v in keys.items()))
            found.update({(d, t): size * value for d, t, value in frame.select("d", "t", "value").iter_rows()})
        return [found[at] for at in sorted(found)]

    assert last("v_state", 140.0, n="battery") == pytest.approx(levels, abs=1e-6)
    assert last("v_online_integer", 1.0, p="coal_plant") == pytest.approx(online, abs=1e-6)


_NESTINGS = [pytest.param(False, id="two_levels"), pytest.param(True, id="three_levels")]


def _usage_caps(steps: dict, solve: str) -> list[float]:
    """The cap on the net use of the battery at the horizon end of each roll of *solve*."""
    return [hi for name, step in steps.items() if name.startswith(f"{solve}_")
            for _lo, hi in row_bounds(build(step.flex_data), "node_storage_usage_fix_le", "battery,").values()]


@pytest.mark.solver
@pytest.mark.parametrize("between", _NESTINGS)
def test_a_plan_that_fills_the_battery_reaches_the_dispatch_over_a_rolling_storage_solve(tmp_path_factory, between) -> None:
    """*fix_usage*, a single solve over a rolling dispatch, with and without a rolling storage solve between them.

    A MWh costs 50 CUR and is worth 200 at the end, so the plan fills the battery (100 MWh, 10 at the start) with 10 MWh each
    hour: −40 MWh used by t0004 and −80 by t0008.  The first storage roll has realized −40 through its dispatch, so the second one
    may use −80 + 40 = −40.  Before, it did not count them: −80 in 4 h at 10 MW had no solution."""
    storage = {"st": rolling(4, contains="dp")} if between else {}
    steps, _work = _run(tmp_path_factory, {"a": {"contains": "st" if between else "dp"}, **storage, "dp": rolling(2)}, ["a"],
                        {"all": ("t0001", 8.0)}, demand=(10.0,) * 8, coal={"existing": 100.0},
                        battery={**BATTERY, "unit_size_energy": 100.0, "storage_state_start": 0.1,
                                 "storage_nested_method": "fix_usage"})
    assert _by_hour(steps, "v_state", 100.0, n="battery") == pytest.approx([20, 30, 40, 50, 60, 70, 80, 90])
    assert _usage_caps(steps, "st") == pytest.approx([-40.0, -40.0] if between else [])
    assert _usage_caps(steps, "dp") == pytest.approx([-20.0] * 4)


@pytest.mark.solver
@pytest.mark.parametrize("between", _NESTINGS)
def test_a_plan_that_keeps_energy_for_later_binds_the_rolling_storage_solve_below_it(tmp_path_factory, between) -> None:
    """*fix_usage* under a rolling solve (12 h, realizes 8), with and without a rolling storage solve of 4 h below it.

    west needs 10 MWh each hour.  Coal has 10 MW, but not in t0002, t0003 and from t0009 on, where only the battery (60 MWh, full)
    can serve: it gives 20 MWh by t0003 and keeps 40 for t0009 to t0012.  So the plan has 20 MWh used by t0004 and by t0008; the
    dispatch below the first storage roll used them, and the second storage roll may use 20 − 20 = 0.  Before, it got 20 again: the
    battery gave them in t0005 to t0008 in place of coal, and 20 MWh were missing at the end (900 CUR/MWh)."""
    storage = {"st": rolling(4, contains="dp")} if between else {}
    coal = tuple(float(i not in (2, 3)) for i in range(1, 9))
    steps, _work = _run(tmp_path_factory, {"a": rolling(8, 12, contains="st" if between else "dp"), **storage, "dp": rolling(2)},
                        ["a"], {"all": ("t0001", 12.0)}, demand=(10.0,) * 12, coal={"existing": 10.0, "availability": coal},
                        battery={"unit_size_energy": 60.0, "storage_state_start": 1.0, "storage_nested_method": "fix_usage"})
    assert _by_hour(steps, "v_state", 60.0, n="battery") == pytest.approx([60, 50, 40, 40, 40, 40, 40, 40, 30, 20, 10, 0], abs=1e-6)
    assert _usage_caps(steps, "st") == pytest.approx([20.0, 0.0, 40.0] if between else [], abs=1e-6)
    assert _usage_caps(steps, "dp") == pytest.approx([10.0, 10.0, 0.0, 0.0, 20.0, 20.0], abs=1e-6)


# Three periods of 8 h and two storage solves over a rolling dispatch of 2 h: s1 has p2020 and p2025, s2 p2025 and p2030.  All
# demand is 10 MW.  A MWh of coal costs 50 CUR, a MWh in the battery is worth 200 at the end, one not served costs 900.
#   fills: coal has no limit that binds, the inverter 10 MW.  So the battery (300 MWh, 10 at the start) takes 10 MWh each hour:
#          90, 170 and 250 MWh at the period ends; each roll may use −20 MWh.
#   draws: coal has 10 MW, but none in the 3rd, 4th and 7th hour, where the battery (140 MWh, full) gives 10 MWh: 110, 80 and 50 MWh at
#          the period ends; the rolls of a period may use 0, 20, 0 and 10 MWh.
# Before, the dispatch of p2025 below s1 ran too.  What it used did not count, as the one below s2 realizes the hours, and each of its rolls
# started at the end of p2020.  So its rolls could use −20, −40, −60 and −80 MWh (no solution with 10 MW), or 0, 20, 20 and 30.

PERIODS = ["p2020", "p2025", "p2030"]
FILLS = {"coal": {"existing": 100.0}, "battery": {
    **BATTERY, "unit_size_energy": 300.0, "storage_state_start": 10.0 / 300.0, "storage_nested_method": "fix_usage"}}
DRAWS = {"coal": {"existing": 10.0, "availability": tuple(float(i not in (3, 4, 7)) for i in range(1, 9))},
         "battery": {**BATTERY, "unit_size_energy": 140.0, "storage_state_start": 1.0, "storage_nested_method": "fix_usage"}}
FILLED = [10.0 * k for k in range(2, 26)]
DRAWN = [start - used for start in (140, 110, 80) for used in (0, 0, 10, 20, 20, 20, 30, 30)]


def _overlap_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "W-0506" in r.getMessage() or "W-0500" in r.getMessage()]


def _two_storage_solves(tmp_path_factory, above: dict, model: dict, *, first=PERIODS[:2], second=PERIODS[1:], jump=2, top=None):
    """``(steps, level of the battery in the 24 hours)`` with s1 over *first* and s2 over *second*, each *above* the dispatch."""
    top = top or {}
    steps, work = _run(tmp_path_factory, {
        **top, "s1": {"contains": "dp", "periods": first, **above}, "s2": {"contains": "dp", "periods": second, **above},
        "dp": rolling(jump, periods=PERIODS)}, list(top) or ["s1", "s2"], {"all": ("t0001", 8.0)}, demand=(10.0,) * 8, **model)
    assert _realized_hours(work) == sorted(HOUR[:8] * 3)
    level = {}
    for name, step in steps.items():
        if name.startswith("dp"):
            frame = utf8(step.solution.value("v_state")).filter(pl.col("n") == "battery")
            level.update({(d, t): value * model["battery"]["unit_size_energy"] for d, t, value in frame.select("d", "t", "value").iter_rows()})
    return steps, [level[at] for at in sorted(level)]


_ABOVE = [pytest.param({}, id="single"), pytest.param(rolling(8), id="rolling"), pytest.param(rolling(4), id="rolling_half_periods")]


@pytest.mark.solver
@pytest.mark.parametrize("above", _ABOVE)
@pytest.mark.parametrize(("model", "levels", "caps"), [
    pytest.param(FILLS, FILLED, [-20.0] * 4, id="fills"), pytest.param(DRAWS, DRAWN, [0.0, 20.0, 0.0, 10.0], id="draws")])
def test_a_period_of_two_storage_solves_uses_its_plan_once(tmp_path_factory, above, model, levels, caps) -> None:
    """The plan that fills had no solution before; the plan that draws had the same results."""
    steps, found = _two_storage_solves(tmp_path_factory, above, model)
    assert found == pytest.approx(levels, abs=1e-6)
    assert _usage_caps(steps, "dp") == pytest.approx(caps * 3, abs=1e-6)


@pytest.mark.solver
def test_the_end_of_the_model_reaches_the_level_of_the_dispatch_that_counts(tmp_path_factory, capsys, caplog) -> None:
    """A free start: the battery (20 MWh) has to end the model with the level it began it with.  Coal has 10 MW in the first two
    hours, none in the next two and 20 MW after them, for a demand of 10 MW.

    s1 rolls over p2020 by 4 h, s2 over all periods by 8 h; no roll looks further.  The first dispatch roll below s2 sees 8 h:
    it begins with 20 MWh for the 3rd and 4th hour.  After them the battery is empty, and no roll fills it for the next
    period, as none sees that.  Only the end of the model makes the last rolls store the 20 MWh of the beginning.
    Below s1 the first roll sees 4 h, in which coal has nothing to spare, and it began with 0: that start was kept when those rolls
    still ran, and the model ended with 0."""
    with caplog.at_level(logging.WARNING, logger="flextool.warnings"):
        steps, _work = _run(tmp_path_factory, {
            "s1": rolling(4, contains="dp"), "s2": rolling(8, contains="dp", periods=PERIODS), "dp": rolling(2, 8, periods=PERIODS)},
            ["s1", "s2"], {"all": ("t0001", 8.0)}, demand=(10.0,) * 8,
            coal={"existing": 20.0, "availability": (0.5, 0.5, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)},
            battery={"unit_size_energy": 20.0, "storage_start_end_method": "fix_nothing", "storage_solve_horizon_method": "free",
                     "storage_nested_method": "fix_nothing"})
    level = [20.0 * value for name, step in steps.items() if name.startswith("dp")
             for value in utf8(step.solution.value("v_state")).filter(pl.col("n") == "battery").sort("d", "t")["value"][:2]]
    assert level[:4] == pytest.approx([20.0, 20.0, 10.0, 0.0], abs=1e-6)
    assert level[7::8] == pytest.approx([0.0, 0.0, 20.0], abs=1e-6)
    assert [line for line in capsys.readouterr().out.splitlines() if line.startswith("Not solved")] == [
        "Not solved: 4 rolls of solve 'dp' in 's1' (p2020), because solve 'dp' in 's2' dispatches the same time later",
        "Not solved: 2 rolls of solve 's1', because all the rolls in it are left out"]
    assert not _overlap_warnings(caplog)


@pytest.mark.solver
def test_a_roll_into_the_shared_period_stays(tmp_path_factory, capsys, caplog) -> None:
    """Rolls of 3 h: the third one has the last 2 h of p2020, which no other run realizes, and the first hour of p2025.  The log
    names the other 3 that share p2025; the warning is about the hour of the third one."""
    with caplog.at_level(logging.WARNING, logger="flextool.warnings"):
        steps, found = _two_storage_solves(tmp_path_factory, {}, FILLS, jump=3)
    assert "Not solved: 3 rolls of solve 'dp' in 's1' (p2025), because solve 'dp' in 's2' dispatches the same time later" in (
        capsys.readouterr().out.splitlines())
    assert _overlap_warnings(caplog) == [
        "Warning: rolls of solve 'dp' realize the same 1 time steps (1 period); the later is kept [W-0506]"]
    assert found == pytest.approx(FILLED, abs=1e-6)
    assert [name for name in steps if name.startswith("dp")] == [f"dp_roll_{k}" for k in (0, 1, 2, 6, 7, 8, 9, 10, 11)]


@pytest.mark.solver
def test_storage_solves_without_a_shared_period_run_every_roll(tmp_path_factory) -> None:
    """Below s2, which has one period, the rolls carry its name."""
    steps, found = _two_storage_solves(tmp_path_factory, {}, FILLS, second=PERIODS[2:])
    assert found == pytest.approx(FILLED, abs=1e-6)
    assert [name for name in steps if name.startswith("dp")] == [
        *(f"dp_roll_{k}" for k in range(8)), *(f"dp_p2030_roll_{k}" for k in range(8, 12))]
    assert _usage_caps(steps, "dp") == pytest.approx([-20.0] * 12)


@pytest.mark.solver
def test_a_solve_above_both_storage_solves_counts_a_shared_period_once(tmp_path_factory, monkeypatch) -> None:
    """One solve over all three periods above s1 and s2, which roll by 4 h: −40 MWh for each of their rolls.

    What the dispatch used, −80 MWh a period, counts once for the solve above, also in p2025.  s1 counts p2020, s2 the other two."""
    from flextool.engine.solve._run_model import _native_run_model

    made = []

    class Kept(_native_run_model.RealizedTimeline):
        def __init__(self, *args, **more) -> None:
            super().__init__(*args, **more)
            made.append(self)

    monkeypatch.setattr(_native_run_model, "RealizedTimeline", Kept)
    steps, found = _two_storage_solves(tmp_path_factory, rolling(4), FILLS, top={"a": {"contains": ("s1", "s2"), "periods": PERIODS}})
    assert found == pytest.approx(FILLED, abs=1e-6)
    assert _usage_caps(steps, "s1") == pytest.approx([-40.0] * 2)
    assert _usage_caps(steps, "s2") == pytest.approx([-40.0] * 4)
    assert _usage_caps(steps, "dp") == pytest.approx([-20.0] * 12)
    (timeline,) = made
    used = {scope: {period: value for _node, period, value in timeline.total("storage_usage", scope=scope).iter_rows()}
            for scope in (("a", None), ("s1", "a"), ("s2", "a"))}
    assert used[("a", None)] == pytest.approx(dict.fromkeys(PERIODS, -80.0))
    assert used[("s1", "a")] == pytest.approx({"p2020": -80.0})
    assert used[("s2", "a")] == pytest.approx({"p2025": -80.0, "p2030": -80.0})


@pytest.mark.solver
def test_hours_that_no_solve_realizes_are_in_the_log(tmp_path_factory, caplog) -> None:
    """The storage solve starts at t0003, so nobody dispatches t0001 and t0002: the run says so."""
    solves = {"st": rolling(2, contains="dp", timeset="late"), "dp": rolling(1)}
    with caplog.at_level(logging.WARNING, logger="flextool.warnings"):
        _steps, work = _run(tmp_path_factory, solves, ["st"], {"all": ("t0001", 4.0), "late": ("t0003", 2.0)})
    assert _realized_hours(work) == ["t0003", "t0004"]
    assert [r.getMessage() for r in caplog.records if "W-0560" in r.getMessage()] == [
        "Warning: the results lack 2 time steps of solve 'dp' (1 period) [W-0560]"]


# ---------------------------------------------------------------------------
# A roll or solve that ends just before the position at which it starts, in a later period
#
# The last half of p2020 (t0005-t0008) and then the first half of p2025 (t0001-t0004): as one solve, or as the second roll where
# the rolls of two periods of 8 h jump 4 h and look 8 h ahead.  t0004 stands just before t0005 on the timeline, but it is the end
# of the solve.  The first step of the roll continues p2020 t0004, which the roll before it realized; that of a solve is free.

HALVES = {"first": ("t0001", 4.0), "second": ("t0005", 4.0)}
TURN = {"timeset": {"p2020": "second", "p2025": "first"}}
ALL = {"all": ("t0001", 8.0)}
WEST = ["coal_plant", "west"]
#: 10 MW per hour, of 100 MW.
RAMP = (["unit__outputNode", WEST, "ramp_method", b64("ramp_limit")],
        *(["unit__outputNode", WEST, f"ramp_speed_{way}", b64(0.1 / 60.0)] for way in ("up", "down")))
LAST_MW = {"existing": {"p2020": 1.0, "p2025": 0.1}, "virtual_unitsize": 100.0}


def _coal(step) -> list[float]:
    """The MW of coal_plant in the steps of *step*, in solve order."""
    flow = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "coal_plant")
    return [100.0 * mw for mw in utf8(step.flex_data.dt).join(flow, on=["d", "t"], how="left", maintain_order="left")["value"]]


def _follows(step) -> list[tuple]:
    """The links to p2020 t0005."""
    link = utf8(step.flex_data.dt_ramp_link)
    return link.filter((pl.col("d") == "p2020") & (pl.col("t") == "t0005")).rows()


@pytest.mark.solver
@pytest.mark.parametrize(("solve", "timesets", "timeline", "steps_in_half", "up"), [
    pytest.param({"periods": PERIODS[:2], **rolling(4, 8)}, ALL, None, 4, 10.0, id="rolls"),
    # Steps of 2 h: 20 MW from one to the next.  Before: 30 and 40 MW.
    pytest.param({"periods": PERIODS[:2], "new_stepduration": 2.0, **rolling(4, 8)}, ALL, None, 2, 20.0, id="rolls_of_steps_of_2_h"),
    # t0001-t0004 of 1 h and t0005-t0008 of 2 h: 15 MW from t0004 to t0005.  The second roll has the 8 h of p2020 and 4 h of p2025.
    # Before: 25, 40, 40, 40 MW.
    pytest.param({"periods": PERIODS[:2], "rolling_solve_horizon": 12.0, "rolling_solve_jump": 4.0, "solve_mode": "rolling_window"}, ALL,
                 (1.0,) * 4 + (2.0,) * 4, 4, 15.0, id="rolls_of_unequal_steps"),
    pytest.param(TURN, HALVES, None, 4, None, id="single_solve"),
])
def test_a_ramp_starts_from_the_hour_before_and_not_from_the_end_of_the_look_ahead(
        tmp_path_factory, solve, timesets, timeline, steps_in_half, up) -> None:
    """West needs 40 MW.  Coal has 100 MW in p2020 and 10 MW in p2025, and may change by 10 MW per hour: 40 MW in all of p2020,
    10 MW in p2025.

    Before, t0005 of p2020 could be at most 10 MW above t0004 of p2025, the last hour of the solve: 20, 30, 40 and 40 MW, although
    the roll before had 40 MW in t0004.  Nothing said so."""
    hours = timeline or (1.0,) * 8
    lengths = (["timeline", "y2020", "timestep_duration", _hours(hours, 1.0)],)
    steps, _work = _run(tmp_path_factory, {"dp": solve}, ["dp"], timesets, demand=tuple(40.0 * h for h in hours), battery=None, coal=LAST_MW,
                        more=(*RAMP, *lengths))
    solved = list(steps.values())
    turn = solved[0] if up is None else solved[1]
    assert _coal(turn) == pytest.approx([40.0] * steps_in_half + [10.0] * steps_in_half, abs=1e-6)
    assert _follows(turn) == []
    rows = row_bounds(build(turn.flex_data), "ramp_sink_up_constraint", "coal_plant,coal_market,west,p2020,t0005")
    # In units of 100 MW: the 40 MW of p2020 t0004 and the ramp from there.
    assert [limit for _low, limit in rows.values()] == pytest.approx([] if up is None else [(40.0 + up) / 100.0])


@pytest.mark.solver
def test_the_units_online_of_a_solve_do_not_follow_its_last_hour(tmp_path_factory) -> None:
    """West needs 60, 60, 10 and 10 MW in p2020 and 10 MW in the 4 h of p2025; one unit of 100 MW, a start costs 1000 CUR.

    Whether the unit ran before the solve is open, so it is on for 2 h without a start and then off: 120 MWh of coal for 6000 CUR and
    60 MWh not served for 54000.  Before, t0005 followed the last hour of the solve, so the unit had to start and to stay on for 4 h:
    1000, 220 MWh of coal for 11000, 80 MWh spilled for 64000 and 40 not served for 36000, 112000 CUR."""
    steps, _work = _run(tmp_path_factory, {"dp": TURN}, ["dp"], HALVES, demand=(10.0,) * 4 + (60.0, 60.0, 10.0, 10.0), battery=None,
                        coal={**ONE_UNIT, "existing": 1.0, "startup_cost": 10.0})
    (step,) = steps.values()
    assert _coal(step) == pytest.approx([60.0, 60.0] + [0.0] * 6, abs=1e-6)
    assert utf8(step.solution.value("v_startup_integer"))["value"].sum() == pytest.approx(0.0, abs=1e-6)
    # 5 years of 8760 h for the 4 h of each period.
    assert step.solution.obj == pytest.approx(60_000.0 * 5 * 8760 / 4, rel=1e-6)


@pytest.mark.solver
def test_a_storage_solve_looks_from_one_period_into_the_next(tmp_path_factory) -> None:
    """The storage solve rolls over both periods by 4 h and looks 8 h ahead.  Before, its second roll stopped the run.

    p2020 as with one period.  p2025 begins with the 40 MWh that it ends with: the battery holds them in t0001, gives 10 in
    t0002 and takes 10 in t0003 to t0005, until it is full; in t0006 the unit spills 40.

    The second storage roll has the unit on for 2 h more: 100 MWh of coal, 60 spilled and 20 into the battery (60 MWh).  The battery
    serves t0007, t0008 and t0002 of p2025 (30 MWh); then the unit gives 70 and 50 MWh, 30 of them spilled and 20 stored (50 MWh).
    11000 CUR for 220 MWh of coal, 72000 for 90 MWh spilled, and 10000 for the 50 MWh in the battery at the end: 73000."""
    steps, work = _run(tmp_path_factory, {"st": rolling(4, 8, contains="dp", periods=PERIODS[:2]), "dp": rolling(2, periods=PERIODS[:2])},
                       ["st"], ALL)
    assert _realized_hours(work) == sorted(HOUR[:8] * 2)
    at_end = (40.0, 30.0, 40.0, 50.0, 60.0, 60.0, 50.0, 40.0)
    for period, level in (("p2020", LEVEL), ("p2025", at_end)):
        assert _by_hour(steps, "v_state", 60.0, n="battery", d=period) == pytest.approx(level, abs=1e-6)
        assert _by_hour(steps, "v_online_integer", p="coal_plant", d=period) == pytest.approx(ONLINE, abs=1e-6)
        assert _by_hour(steps, "v_flow", 100.0, p="coal_plant", d=period) == pytest.approx(COAL, abs=1e-6)
    above = [step for name, step in steps.items() if name.startswith("st")]
    assert len(above) == 4
    assert _follows(above[1]) == []
    # 5 years of 8760 h for the 8 h of each period.
    assert above[1].solution.obj == pytest.approx(73_000.0 * 5 * 8760 / 8, rel=1e-6)


@pytest.mark.solver
def test_linear_units_online_go_on_over_the_turn_of_a_period(tmp_path_factory) -> None:
    """One level and units that are online in part.  Before, the second roll stopped the run: p2020 t0005 had the units of the
    roll before and followed the last step of its own roll too."""
    steps, _work = _run(tmp_path_factory, {"dp": rolling(4, 8, periods=PERIODS[:2])}, ["dp"], ALL,
                        coal={**ONE_UNIT, "startup_method": "linear"})
    assert len(steps) == 4
    turn = steps["dp_roll_1"]
    assert _follows(turn) == []
    assert utf8(turn.flex_data.dt_online_carry).select("d", "t").unique().rows() == [("p2020", "t0005")]
