"""Market designs are read and checked when the input is read (``specs/market_simulation/design.md`` §2–3).

``SolveConfig.load_from_db`` reads the market-stage parameters and stops with an error naming the solve and the
parameter for each rule of §3.  Databases are built from the schema JSON (``tests/engine/_tiny_model_db.py``);
nothing is solved.  Spec: ``specs/market_simulation/m1a/spec.md``.

The valid design (the example of design.md §2, hours): ``market`` runs ``day_ahead`` (jump 24, horizon 36,
decision_offset 12, lead_time 12, fixing_duration 24, fixes online -> thermal, reserve -> all), ``intraday`` (jump 1,
horizon 6, lead_time 1, fixes flow -> thermal) and ``real_time`` (jump 1, horizon 1, no solve_mode: a stage rolls).
It passes every rule: the intervals 24, 1, 1 nest (24 / 1 = 24); the horizons cover lead + fixing window (36 >= 12 +
24, 6 >= 1 + 1 (fixing = the jump), 1 >= 0 + 1); every fixing window is at least the jump; the last stage has no
lead time and no fixes (= everything).
"""
from __future__ import annotations

import pytest
import spinedb_api as api

from flextool.engine.input._market_config import ALL, DECISION_TYPES, market_design
from flextool.engine.input._solve_config import SolveConfig
from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine import _tiny_model_db as T


def _solves(**changes: dict) -> dict[str, dict]:
    """The valid design; ``changes`` = ``{solve: {parameter: value or None (removed)}}`` (a new solve is a dispatch
    solve with those values)."""
    roll = {"solve_mode": "rolling_window"}
    solves = {
        "market": T.dispatch_solve(solve_mode="market_design",
                                   market_stages=T.arr(["day_ahead", "intraday", "real_time"])),
        "day_ahead": T.dispatch_solve(**roll, rolling_solve_jump=24.0, rolling_solve_horizon=36.0,
                                      decision_offset=12.0, lead_time=12.0, fixing_duration=24.0,
                                      fixes=T.tmap({"online": "thermal", "reserve": ALL}, "decision_type")),
        "intraday": T.dispatch_solve(**roll, rolling_solve_jump=1.0, rolling_solve_horizon=6.0, lead_time=1.0,
                                     fixes=T.tmap({"flow": "thermal"}, "decision_type")),
        "real_time": {**T.dispatch_solve(rolling_solve_jump=1.0, rolling_solve_horizon=1.0)},
        "other": T.dispatch_solve(),
    }
    del solves["real_time"]["solve_mode"]
    for solve, params in changes.items():
        solves.setdefault(solve, T.dispatch_solve())
        for par, value in params.items():
            if value is None:
                solves[solve].pop(par, None)
            else:
                solves[solve][par] = value
    return solves


def _load(tmp_path, *, model_solves=("market",), groups=("thermal",), extensions=None, **changes) -> SolveConfig:
    url = T.build_db(tmp_path, _solves(**changes), model_solves=list(model_solves), groups=tuple(groups),
                     extensions=extensions)
    return SolveConfig.load_from_db_url(url, T.SCENARIO)


def _error(tmp_path, **kwargs) -> str:
    with pytest.raises(FlexToolConfigError) as err:
        _load(tmp_path, **kwargs)
    return str(err.value)


def test_the_valid_design_loads_with_its_defaults(tmp_path) -> None:
    design = market_design(_load(tmp_path), "market")
    assert [s.name for s in design.stages] == ["day_ahead", "intraday", "real_time"]
    day_ahead, intraday, real_time = design.stages
    assert (day_ahead.jump, day_ahead.horizon, day_ahead.decision_offset, day_ahead.lead_time,
            day_ahead.fixing_duration) == (24.0, 36.0, 12.0, 12.0, 24.0)
    assert day_ahead.fixes == {"online": "thermal", "reserve": ALL}
    # No decision_offset / fixing_duration: 0 and the jump (1 h).
    assert (intraday.decision_offset, intraday.lead_time, intraday.fixing_duration) == (0.0, 1.0, 1.0)
    assert intraday.fixes == {"flow": "thermal"}
    # No fixes: every decision type for every entity; no lead_time: 0.
    assert real_time.fixes == dict.fromkeys(DECISION_TYPES, ALL) and real_time.lead_time == 0.0
    assert design.realization is real_time


def test_a_solve_that_is_no_market_design_has_none(tmp_path) -> None:
    assert market_design(_load(tmp_path), "other") is None


def test_intervals_that_do_not_nest_stop(tmp_path) -> None:
    # 24 / 5 is not whole (intraday: 6 >= 1 + 5 still holds).
    msg = _error(tmp_path, intraday={"rolling_solve_jump": 5.0})
    assert "solve 'market'" in msg and "rolling_solve_jump" in msg
    assert "'day_ahead' (24 h)" in msg and "'intraday' (5 h)" in msg


def test_a_horizon_shorter_than_lead_plus_fixing_stops(tmp_path) -> None:
    msg = _error(tmp_path, day_ahead={"rolling_solve_horizon": 30.0})  # 30 < 12 + 24
    assert "solve 'day_ahead'" in msg and "rolling_solve_horizon (30 h)" in msg and "lead_time (12 h)" in msg


def test_a_fixing_window_shorter_than_the_jump_stops(tmp_path) -> None:
    msg = _error(tmp_path, day_ahead={"fixing_duration": 12.0})  # 12 < 24: gaps between the windows
    assert "solve 'day_ahead'" in msg and "fixing_duration (12 h)" in msg and "rolling_solve_jump (24 h)" in msg


def test_a_realization_with_a_lead_time_stops(tmp_path) -> None:
    # horizon 2 >= 1 + 1, so only the lead time is wrong.
    msg = _error(tmp_path, real_time={"lead_time": 1.0, "rolling_solve_horizon": 2.0})
    assert "solve 'real_time'" in msg and "realization" in msg and "lead_time 1" in msg


def test_a_realization_that_does_not_fix_everything_stops(tmp_path) -> None:
    msg = _error(tmp_path, real_time={"fixes": T.tmap({"online": "thermal"}, "decision_type")})
    assert "solve 'real_time'" in msg and "realization" in msg and "fixes" in msg


def test_a_realization_with_all_fixes_loads(tmp_path) -> None:
    fixes = dict.fromkeys(DECISION_TYPES, ALL)
    cfg = _load(tmp_path, real_time={"fixes": T.tmap(fixes, "decision_type")})
    assert market_design(cfg, "market").realization.fixes == fixes


def test_a_realization_with_an_empty_fixes_map_stops(tmp_path) -> None:
    # An empty map fixes nothing (the description), so the realization would not fix everything.
    empty = api.Map([], [], index_type=str, index_name="decision_type")
    msg = _error(tmp_path, real_time={"fixes": empty})
    assert "solve 'real_time'" in msg and "realization" in msg and "fixes" in msg


def test_a_stage_in_contains_solves_of_a_solve_outside_the_run_is_fine(tmp_path) -> None:
    # 'other' is not in model.solves, so what it contains does not run.
    cfg = _load(tmp_path, other={"contains_solves": T.arr(["intraday"])})
    assert market_design(cfg, "market") is not None


def test_a_stage_in_model_solves_stops(tmp_path) -> None:
    msg = _error(tmp_path, model_solves=("market", "real_time"))
    assert "solve 'real_time'" in msg and "model.solves" in msg


def test_a_stage_with_contains_solves_stops(tmp_path) -> None:
    msg = _error(tmp_path, intraday={"contains_solves": T.arr(["other"])})
    assert "solve 'intraday'" in msg and "contains_solves" in msg


def test_a_stage_with_investments_stops(tmp_path) -> None:
    msg = _error(tmp_path, intraday={"invest_periods": T.arr(["p1"])})
    assert "solve 'intraday'" in msg and "invest_periods" in msg


def test_a_stage_on_representative_periods_stops(tmp_path) -> None:
    msg = _error(tmp_path, intraday={"period_timeset": T.tmap({"p1": "rp"}, "period")})
    assert "solve 'intraday'" in msg and "rp" in msg and "representative_period_weights" in msg


def test_a_group_named_all_stops_a_market_design(tmp_path) -> None:
    msg = _error(tmp_path, groups=("thermal", ALL))
    assert "group 'all'" in msg


def test_a_group_named_all_is_fine_without_a_market_design(tmp_path) -> None:
    cfg = _load(tmp_path, model_solves=("other",), groups=("thermal", ALL))
    assert market_design(cfg, "other") is None


def test_integrity_of_the_stages_and_fixes(tmp_path) -> None:
    msg = _error(tmp_path, market={"market_stages": T.arr(["day_ahead", "nope", "real_time", "real_time"])},
                 day_ahead={"fixes": T.tmap({"commitment": "thermal", "online": "hydro"}, "decision_type")})
    assert "market_stages names 'nope', which is no solve" in msg
    assert "market_stages lists 'real_time' twice" in msg
    assert "decision type 'commitment'" in msg and "fixes names 'hydro' for online, which is no group" in msg


def test_a_market_design_without_stages_stops(tmp_path) -> None:
    msg = _error(tmp_path, market={"market_stages": None})
    assert "solve 'market'" in msg and "no market_stages" in msg


def test_without_reserves_the_decision_types_are_online_and_flow(tmp_path) -> None:
    """A database with complex solves but not reserves: the realization fixes everything with online and flow for
    all, and a reserve fix is refused (the core description of fixes names online and flow only)."""
    only = ("complex_solves",)
    fixes = T.tmap({"online": ALL, "flow": ALL}, "decision_type")
    cfg = _load(tmp_path, extensions=only, real_time={"fixes": fixes},
                day_ahead={"fixes": T.tmap({"online": "thermal"}, "decision_type")})
    assert market_design(cfg, "market").realization.fixes == {"online": ALL, "flow": ALL}
    (tmp_path / "b").mkdir()
    msg = _error(tmp_path / "b", extensions=only)  # day_ahead fixes reserve -> all
    assert "solve 'day_ahead'" in msg and "decision type 'reserve'" in msg


def test_what_a_stage_needs_to_run(tmp_path) -> None:
    """A stage runs on its own period_timeset; the realization realizes its realized_periods."""
    msg = _error(tmp_path, intraday={"period_timeset": None}, real_time={"realized_periods": None})
    assert "solve 'intraday'" in msg and "no period_timeset" in msg
    assert "solve 'real_time'" in msg and "no realized_periods" in msg


def test_a_single_solve_stage_decides_once(tmp_path) -> None:
    """A stage with solve_mode single_solve rolls once over the rest of the clock: rolling_window with jump and
    horizon ONCE (its own rolling times are not read), out of the nesting check (24 h day-ahead with a single-solve
    intraday would not nest otherwise), and a fixing_duration shorter than its (infinite) jump is no error."""
    from flextool.engine.input._market_config import ONCE, market_stage

    cfg = _load(tmp_path, intraday={"solve_mode": "single_solve", "rolling_solve_jump": 5.0,
                                    "fixing_duration": 3.0})
    assert cfg.solve_modes["intraday"] == "rolling_window"
    assert cfg.rolling_times["intraday"][:2] == [ONCE, ONCE]
    stage = market_stage(cfg, "intraday")
    assert (stage.jump, stage.horizon, stage.fixing_duration) == (ONCE, ONCE, 3.0)


def test_a_contained_market_design_stops(tmp_path) -> None:
    msg = _error(tmp_path, model_solves=("other",), other={"contains_solves": T.arr(["market"])})
    assert "solve 'market'" in msg and "contained in another solve" in msg


def test_a_market_design_inside_an_investment_solve_stops(tmp_path) -> None:
    """An investment solve decides only investments: the error names the design and the investment solve, also two
    levels up (``inv`` contains ``mid``, which contains the design)."""
    invest = {"invest_periods": T.arr(["p1"])}
    msg = _error(tmp_path, model_solves=("other",), other={**invest, "contains_solves": T.arr(["market"])})
    assert "solve 'market' is a market design inside the investment solve 'other'" in msg
    assert "contained in another solve" not in msg
    (tmp_path / "nested").mkdir()
    msg = _error(tmp_path / "nested", model_solves=("inv",), inv={**invest, "contains_solves": T.arr(["mid"])},
                 mid={"contains_solves": T.arr(["market"])})
    assert "solve 'market' is a market design inside the investment solve 'inv'" in msg


def test_the_stages_run_with_their_design(tmp_path) -> None:
    """solves_in_run lists the stages after their design; a stage without solve_mode rolls; the stages have their
    timesets."""
    cfg = _load(tmp_path)
    assert cfg.solves_in_run() == ["market", "day_ahead", "intraday", "real_time"]
    assert cfg.solves_in_run(stages=False) == ["market"]
    assert cfg.solve_modes["real_time"] == "rolling_window"
    assert cfg.timesets_used_by_solves["real_time"] == [("p1", "full")]


def test_a_design_with_rolling_duration_zero_stops(tmp_path) -> None:
    """Before, 0 on the design solve meant the whole timeline."""
    msg = _error(tmp_path, market={"rolling_duration": 0.0})
    assert msg.startswith("solve 'market' has rolling_duration 0.0: give a positive number of hours"), msg


def test_a_design_with_a_rolling_duration_loads(tmp_path) -> None:
    for sub, duration in (("hours", 12.0), ("all", -1.0)):
        (tmp_path / sub).mkdir()
        assert market_design(_load(tmp_path / sub, market={"rolling_duration": duration}), "market") is not None


def test_a_stage_with_rolling_duration_stops(tmp_path) -> None:
    msg = _error(tmp_path, intraday={"rolling_duration": 4.0})
    assert "solve 'intraday'" in msg and "rolling_duration" in msg


def test_a_design_outside_the_run_changes_nothing(tmp_path) -> None:
    """The run is 'other' only: the stages of the unused design 'market' keep their own solve_mode and are no
    planning stages."""
    from flextool.engine.input._market_config import is_planning_stage

    cfg = _load(tmp_path, model_solves=("other",))
    assert "real_time" not in cfg.solve_modes and not is_planning_stage(cfg, "day_ahead")


def test_a_stage_with_benders_stops(tmp_path) -> None:
    # A stage decides no investments and writes its fixes from a whole-model solution.
    msg = _error(tmp_path, day_ahead={"decomposition": "benders"})
    assert "solve 'day_ahead'" in msg and "decomposition benders" in msg
