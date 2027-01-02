"""Time-series keys that are not time steps of any timeline (#205).

The readers join a time series with the solve's time steps, so a key that is not a time step of a timeline was
dropped without a word.  ``validate_time_series_keys`` (``input_derivation.run``, once per run) stops the run on a
value with a key that is a time step of no timeline in the database (input that matches nothing), and when none of a
value's time keys is on a timeline of the scenario.  Keys of another alternative's timeline are data of another
scenario: no error, no warning, and the model is the one measured before the check.

Databases are ``tests/fixtures/tests.json`` + one override alternative on the chain ``init, west, coal`` (timeline
``y2020`` = t0001..t0072, 1 h steps; ``west.inflow`` hourly over t0001..t0072).  Key counts worked out by hand:
- 3 h timeline t0001, t0004, ..., t0070 (24 steps) with the hourly inflow: 72 - 24 = 48 keys are off this
  scenario's timeline, but each is a step of y2020 in alternative ``init`` (hourly): no error, no warning;
- the hourly inflow plus t0073..t0080: 8 of 80 keys are on no timeline, the first t0073..t0077.
"""
from __future__ import annotations

import base64
import json

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import BASE_FIXTURE_JSON, PLANT_CHAIN, b64, make_db, run


def _west_hourly() -> list:
    data = json.loads(BASE_FIXTURE_JSON.read_text())
    west = next(pv for pv in data["parameter_values"]
                if pv[0] == "node" and pv[1] == "west" and pv[2] == "inflow" and pv[4] == "west")
    return json.loads(base64.b64decode(west[3][0]))["data"]


HOURLY = _west_hourly()
EXTRA = HOURLY + [[f"t{i:04d}", -1e5] for i in range(73, 81)]


def _map(data: list, index_name: str | None = "time") -> list:
    m = {"index_type": "str", "data": data}
    if index_name is not None:
        m["index_name"] = index_name
    return b64(m, "map")


TIMELINE_3H = [["timeline", "y2020", "timestep_duration", _map([[f"t{i:04d}", 3.0] for i in range(1, 73, 3)])],
               ["timeset", "2day", "timeset_duration", _map([["t0001", 24.0]])]]
NSD3 = ["solve", "y2020_2day_dispatch", "new_stepduration", b64(3.0, "float")]

# The error of the hourly inflow plus t0073..t0080 (alternative filled in).
ERROR_C = ("node 'west' parameter 'inflow' (alternative '{alt}'): 8 of its 80 time keys are not time steps of any "
           "timeline (t0073, t0074, t0075, t0076, t0077 and 3 more).")


def _db(tmp_path_factory, alt: str, values: list) -> tuple[str, str]:
    return make_db(tmp_path_factory, alt=alt, values=values, base_chain=PLANT_CHAIN)


def _validate(url: str, scenario: str) -> None:
    from flextool.engine.input._storage_step import with_storages
    from flextool.input_data import load_input
    from flextool.input_derivation._validators import TimeFacts, validate_time_series_keys

    data = load_input(url, scenario)
    validate_time_series_keys(with_storages(data)[0], TimeFacts(data))


def test_keys_of_another_alternatives_timeline_pass(tmp_path_factory) -> None:
    """The hourly inflow on this scenario's 3 h timeline: its other keys are steps of y2020 in ``init``, another
    scenario's timeline.  No error, no warning; the objective is the one measured before the check."""
    alt = "b205_a_hourly_on_3h"
    with capture_coded() as got:
        steps = run(tmp_path_factory, *_db(tmp_path_factory, alt, TIMELINE_3H + [["node", "west", "inflow",
                                                                               _map(HOURLY)]]))
    assert got.codes() == []
    assert list(steps.values())[-1].solution.obj == pytest.approx(92_235_500.0, rel=1e-9)


@pytest.mark.parametrize("alt, values", [
    ("b205_c_extra_keys", [["node", "west", "inflow", _map(EXTRA)]]),
    ("b205_b_nsd_extra_keys", [NSD3, ["node", "west", "inflow", _map(EXTRA)]]),
    ("b205_rolling", [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
                      ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(24.0, "float")],
                      ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(12.0, "float")],
                      ["node", "west", "inflow", _map(EXTRA)]]),
])
def test_keys_on_no_timeline_stop_the_run(tmp_path_factory, alt, values) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, *_db(tmp_path_factory, alt, values))
    msg = str(err.value)
    assert msg.startswith("Time series with keys that are not time steps: " + ERROR_C.format(alt=alt)), msg
    assert msg.endswith("Rename the keys to time steps of a timeline, or remove them."), msg


def test_no_key_on_a_timeline_is_an_error(tmp_path_factory) -> None:
    wrong_case = [[k.upper(), v] for k, v in HOURLY]
    url, scen = _db(tmp_path_factory, "b205_wrong_case", [["node", "west", "inflow", _map(wrong_case)]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    msg = str(err.value)
    assert ("node 'west' parameter 'inflow' (alternative 'b205_wrong_case'): none of its 72 time keys (T0001, "
            "T0002, T0003 ...) is a time step of a timeline. Did you mean 't0001' (for 'T0001')? Time step names "
            "are case sensitive.") in msg and "y2020: t0001 .. t0072" in msg, msg
    assert msg.startswith("Time series with no key on a timeline: ") and msg.endswith(
        "Rename the keys to time steps of a timeline, or remove the value."), msg


def test_no_key_on_a_timeline_without_a_case_match_has_no_case_hint(tmp_path_factory) -> None:
    url, scen = _db(tmp_path_factory, "b205_x_keys", [["node", "west", "inflow", _map([["x0001", 1.0]])]])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(url, scen)
    msg = str(err.value)
    assert "none of its 1 time keys (x0001)" in msg and "case sensitive" not in msg and "Did you" not in msg, msg


@pytest.mark.parametrize("index_name", [None, "period"])
def test_period_map_of_another_scenarios_periods_is_not_an_error(tmp_path_factory, index_name) -> None:
    """p2030 and p2035 are periods of other scenarios of tests.json (this one's only period is p2020): the map is
    a period map, the unit gets no value in this solve (docs: entities_and_time.md); no error, no warning."""
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, f"b205_other_periods_{index_name}", [
            ["unit", "coal_plant", "availability", _map([["p2030", 0.5], ["p2035", 0.6]], index_name)]]))
    assert got.codes() == [], got.codes()


@pytest.mark.parametrize("keys, time_error", [
    (["t0099"], True),        # the form of a time step (past the end of t0001..t0072): a time series
    (["T0001"], True),        # a time step in another case
    (["p2050"], False),       # a period of no solve: the period-key check's error (test_period_key_checks.py)
    (["p_none"], False),
])
def test_unnamed_map_keyed_by_neither_is_time_only_when_it_looks_like_time(tmp_path_factory, keys,
                                                                          time_error) -> None:
    """availability takes a period or a time map.  An unnamed map whose keys are neither periods nor time steps
    is a time series with no key on a timeline when its keys look like time steps; otherwise it is left to the
    period-key check (orchestrator decision on #205 vs item 168)."""
    url, scen = _db(tmp_path_factory, f"b205_neither_{keys[0]}", [
        ["unit", "coal_plant", "availability", _map([[k, 0.5] for k in keys], None)]])
    if time_error:
        with pytest.raises(FlexToolConfigError) as err:
            _validate(url, scen)
        assert f"none of its 1 time keys ({keys[0]})" in str(err.value), str(err.value)
    else:
        _validate(url, scen)


def _datetime_timeline() -> list:
    return [["timeline", "y2050", "timestep_duration", _map([[s, 1.0] for s in _datetime_steps(0, 72)])]]


@pytest.mark.parametrize("form", ["space", "no_seconds"])
def test_date_time_map_keys_are_compared_as_parsed(tmp_path_factory, form) -> None:
    """``2050-01-01 00:00:00`` and ``2050-01-01T00:00`` parse to the timeline's ``2050-01-01T00:00:00``."""
    steps = _datetime_steps(0, 72)
    keys = [s.replace("T", " ") for s in steps] if form == "space" else [s[:-3] for s in steps]
    inflow = b64({"index_type": "date_time", "index_name": "time", "data": [[k, 1.0] for k in keys]}, "map")
    with capture_coded() as got:
        _validate(*make_db(tmp_path_factory, alt=f"b205_dt_{form}", base_chain=PLANT_CHAIN,
                           values=_datetime_timeline() + [["node", "west", "inflow", inflow]],
                           entities=[["timeline", "y2050", None]]))
    assert got.codes() == [], got.codes()


def test_stamps_of_another_year_say_so(tmp_path_factory) -> None:
    keys = [s.replace("2050", "2030") for s in _datetime_steps(0, 72)]
    inflow = b64({"index_type": "date_time", "index_name": "time", "data": [[k, 1.0] for k in keys]}, "map")
    url, scen = make_db(tmp_path_factory, alt="b205_dt_year", base_chain=PLANT_CHAIN,
                        values=_datetime_timeline() + [["node", "west", "inflow", inflow]],
                        entities=[["timeline", "y2050", None]])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(url, scen)
    msg = str(err.value)
    assert "Its stamps are of year 2030, the timelines' of 2050." in msg and "case sensitive" not in msg, msg


def test_series_on_a_timeline_of_another_scenario_passes(tmp_path_factory) -> None:
    """Timeline ``y2030`` has its timestep_duration only in alternative ``b205_other_tl``, which this scenario does
    not include: a series keyed on its steps is data of another scenario -> no error, no warning."""
    data = json.loads(BASE_FIXTURE_JSON.read_text())
    data["alternatives"].append(["b205_other_tl", ""])
    data["entities"].append(["timeline", "y2030", None])
    data["parameter_values"].append(["timeline", "y2030", "timestep_duration",
                                     _map([[f"h{i:04d}", 1.0] for i in range(1, 25)]), "b205_other_tl"])
    work = tmp_path_factory.mktemp("b205_other_tl_fixture")
    (work / "tests.json").write_text(json.dumps(data))
    url, scen = make_db(tmp_path_factory, alt="b205_on_other_tl", base_chain=PLANT_CHAIN,
                        fixture_json=work / "tests.json",
                        values=[["node", "west", "inflow", _map([[f"h{i:04d}", 1.0] for i in range(1, 25)])]])
    with capture_coded() as got:
        _validate(url, scen)
    assert got.codes() == [], got.codes()


def test_series_longer_than_the_timeset_passes(tmp_path_factory) -> None:
    # All 72 keys are steps of the timeline; the timeset uses 24 of them.
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, "b205_subset", [
            ["timeset", "2day", "timeset_duration", _map([["t0001", 24.0]])],
            ["node", "west", "inflow", _map(HOURLY)]]))
    assert got.codes() == [], got.codes()


def test_unnamed_stochastic_map_branch_names_are_not_time_keys(tmp_path_factory) -> None:
    def level(data):
        return {"type": "map", "index_type": "str", "data": data}
    times = level([[k, v] for k, v in HOURLY])
    stoch = b64({"index_type": "str", "data": [
        [branch, level([["t0001", times], ["t0025", times]])] for branch in ("upper", "lower")]}, "map")
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, "b205_stochastic", [["node", "west", "inflow", stoch]]))
    assert got.codes() == [], got.codes()


def test_unnamed_stochastic_map_off_time_key_stops_the_run(tmp_path_factory) -> None:
    def level(data):
        return {"type": "map", "index_type": "str", "data": data}
    times = level([[k, v] for k, v in HOURLY] + [["t0099", 1.0]])
    stoch = b64({"index_type": "str", "data": [["upper", level([["t0001", times]])]]}, "map")
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*_db(tmp_path_factory, "b205_stochastic_off", [["node", "west", "inflow", stoch]]))
    assert ("node 'west' parameter 'inflow' (alternative 'b205_stochastic_off'): 1 of its 73 time keys is not a "
            "time step of any timeline (t0099).") in str(err.value), str(err.value)


def _datetime_steps(first_hour: int, n: int) -> list[str]:
    return [f"2050-01-{1 + h // 24:02d}T{h % 24:02d}:00:00" for h in range(first_hour, first_hour + n)]


@pytest.mark.parametrize("start, error", [
    ("2050-01-01T00:00:00", None),
    # one hour later: the last stamp 2050-01-04T00:00:00 is past the 72-step timeline
    ("2050-01-01T01:00:00", "1 of its 72 time keys is not a time step of any timeline (2050-01-04T00:00:00)"),
])
def test_datetime_map_on_a_datetime_timeline(tmp_path_factory, start, error) -> None:
    """A map indexed by date-time stamps (written ``2050-01-01 00:00``) on a timeline whose steps are ISO stamps: the
    stamps are compared as dates."""
    # a second timeline (the other series of the chain stay on y2020's t0001..t0072)
    timeline = [["timeline", "y2050", "timestep_duration", _map([[s, 1.0] for s in _datetime_steps(0, 72)])]]
    first = int(start[11:13])
    series = b64({"index_type": "date_time", "index_name": "time", "data": [
        [stamp.replace("T", " ")[:16], v] for stamp, (_k, v) in zip(_datetime_steps(first, 72), HOURLY)]}, "map")
    db = make_db(tmp_path_factory, alt=f"b205_ts_{start[11:13]}", base_chain=PLANT_CHAIN,
                 values=timeline + [["node", "west", "inflow", series]], entities=[["timeline", "y2050", None]])
    if error is None:
        with capture_coded() as got:
            _validate(*db)
        assert got.codes() == [], got.codes()
    else:
        with pytest.raises(FlexToolConfigError) as err:
            _validate(*db)
        assert error in str(err.value), str(err.value)


def test_timeset_weight_on_a_start_that_is_not_a_step_stops_the_run(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*_db(tmp_path_factory, "b205_weights", [
            ["timeset", "2day", "timeset_weights", _map([["t0001", 0.5], ["x0001", 0.5]])]]))
    assert ("timeset '2day' parameter 'timeset_weights' (alternative 'b205_weights'): 1 of its 2 time keys is not "
            "a time step of any timeline (x0001).") in str(err.value), str(err.value)


@pytest.mark.parametrize("extra, error", [
    ([], None),
    # one key past the end: the period key p2020 is not a time key
    ([["t0073", 1.0]], "1 of its 73 time keys is not a time step of any timeline (t0073)"),
])
def test_period_time_map(tmp_path_factory, extra, error) -> None:
    hourly = [[k, 0.9] for k, _v in HOURLY]
    value = b64({"index_type": "str", "index_name": "period", "data": [
        ["p2020", {"type": "map", "index_type": "str", "index_name": "time", "data": hourly + extra}]]}, "map")
    db = _db(tmp_path_factory, f"b205_pt_{len(extra)}", [["unit", "coal_plant", "availability", value]])
    if error is None:
        with capture_coded() as got:
            _validate(*db)
        assert got.codes() == [], got.codes()
    else:
        with pytest.raises(FlexToolConfigError) as err:
            _validate(*db)
        assert f"unit 'coal_plant' parameter 'availability' (alternative 'b205_pt_1'): {error}." in str(err.value)


@pytest.mark.parametrize("value, off", [
    ([["p2020", [["t0001", 1.0], ["t0002", 2.0]]]], []),
    # a word that a stored map uses, the index name of the level, the period above: keys like any other
    ([["p2020", [["t0001", 1.0], ["time", 2.0]]]], ["time"]),
    ([["p2020", [["t0001", 1.0], ["period", 2.0]]]], ["period"]),
    ([["p2020", [["t0001", 1.0], ["p2020", 2.0]]]], ["p2020"]),
    ([["p2020", [["t0001", 1.0], ["p2020", 2.0], ["t9999", 3.0]]]], ["p2020", "t9999"]),
])
def test_a_stray_key_under_a_period_stops_the_run(tmp_path_factory, value, off) -> None:
    data = [[period, {"type": "map", "index_type": "str", "index_name": "time", "data": inner}] for period, inner in value]
    alt = f"b205_words_{len(value[0][1])}_{value[0][1][1][0]}"
    db = _db(tmp_path_factory, alt, [["unit", "coal_plant", "availability", b64(
        {"index_type": "str", "index_name": "period", "data": data}, "map")]])
    if not off:
        _validate(*db)
        return
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*db)
    verb = "is not a time step" if len(off) == 1 else "are not time steps"
    assert (f"unit 'coal_plant' parameter 'availability' (alternative '{alt}'): {len(off)} of its {len(value[0][1])} time "
            f"keys {verb} of any timeline ({', '.join(off)}).") in str(err.value), str(err.value)


@pytest.mark.parametrize("index_name", ["time", None, "t_start"])
@pytest.mark.parametrize("key", ["time", "period", "t", "data"])
def test_a_stray_key_among_the_time_steps_stops_the_run(tmp_path_factory, key, index_name) -> None:
    """The 72 hourly steps and one key more: 1 of 73, whether the level has a name or not, and whatever the name."""
    alt = f"b205_stray_{key}_{index_name}"
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*_db(tmp_path_factory, alt, [["node", "west", "inflow", _map([*HOURLY, [key, 1.0]], index_name)]]))
    assert (f"node 'west' parameter 'inflow' (alternative '{alt}'): 1 of its 73 time keys is not a time step of any "
            f"timeline ({key}).") in str(err.value), str(err.value)


def test_a_stray_key_alone_stops_the_run(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*_db(tmp_path_factory, "b205_stray_alone", [["node", "west", "inflow", _map([["time", 1.0]])]]))
    assert "none of its 1 time keys (time) is a time step of a timeline." in str(err.value), str(err.value)


def _storage_db(tmp_path_factory, alt: str, values: list, entities: list = (), **sizes) -> tuple[str, str]:
    """Storage ``S`` built into ``west``, with these *values*: its state is ``S|state``, its connection ``S|flow``."""
    own = {"storage_method": "round_trip_combined_limit", "unit_size_energy": 10.0, "unit_size_flow": 1.0, **sizes}
    return make_db(tmp_path_factory, alt=alt, base_chain=PLANT_CHAIN,
                   values=[["storage", "S", name, b64(value)] for name, value in own.items()] + values,
                   entities=[["storage", "S"], ["storage__node", ["S", "west"]], *entities])


def test_a_storages_series_is_named_on_its_node(tmp_path_factory) -> None:
    """The check reads the storages as the engine models them: ``S`` is built into ``west``, its state is ``S|state``."""
    alt = "b205_storage"
    db = _storage_db(tmp_path_factory, alt, [
        ["storage", "S", "self_discharge_loss", _map([["t0001", 0.1], ["tzzz", 0.1]])]])
    with pytest.raises(FlexToolConfigError) as err:
        _validate(*db)
    assert (f"node 'S|state' parameter 'self_discharge_loss' (alternative '{alt}'): 1 of its 2 time keys is not a time "
            "step of any timeline (tzzz).") in str(err.value)


_LINK = ["S", "limit"]


@pytest.mark.parametrize("name, sizes, shown", [
    # the same numbers, and new ones (the square root of the efficiency, a unit conversion)
    ("other_operational_cost", {}, "connection 'S|flow' parameter 'other_operational_cost'"),
    ("efficiency", {}, "connection 'S|flow' parameter 'efficiency'"),
    ("inflow", {}, "node 'S|state' parameter 'inflow'"),
    ("inflow", {"unit_conversion": 0.5}, "node 'S|state' parameter 'inflow'"),
    ("fee_above", {}, "connection__profile 'S|flow/limit' parameter 'fee_above'"),
    ("fee_above", {"unit_conversion": 0.5}, "connection__profile 'S|flow/limit' parameter 'fee_above'"),
])
def test_a_built_in_storages_series_names_its_alternative_and_type(tmp_path_factory, name, sizes, shown) -> None:
    """A value on the internal parts of a storage is the user's: the message has its alternative, and says that it is
    stored as a Spine time series when it is (one of its 2 stamps, 2050-01-01T00:00:00 and an hour later, is no step)."""
    fee = name == "fee_above"
    target = ["storage__profile", _LINK] if fee else ["storage", "S"]
    entities = [["profile", "limit"], ["storage__profile", _LINK]] if fee else []
    link = [["storage__profile", _LINK, "profile_target", b64("charge", "str")],
            ["storage__profile", _LINK, "profile_method", b64("upper_limit", "str")],
            ["profile", "limit", "profile", b64(1.0, "float")]] if fee else []
    alt = f"b205_built_in_{name}_{len(sizes)}"
    series = b64({"index": {"start": "2050-01-01T00:00:00", "resolution": "1h", "ignore_year": False, "repeat": False},
                  "data": [0.5, 0.6]}, "time_series")
    for value, expected in (
            (_map([["t0001", 0.5], ["tzzz", 0.5]]), "1 of its 2 time keys is not a time step of any timeline (tzzz)."),
            (series, "none of its 2 time keys (2050-01-01T00:00:00, 2050-01-01T01:00:00) is a time step of a timeline. "
                     "It is stored as a Spine time series, which FlexTool reads by its time stamps.")):
        db = _storage_db(tmp_path_factory, alt, [*link, [*target, name, value]], entities, **sizes)
        with pytest.raises(FlexToolConfigError) as err:
            _validate(*db)
        assert f"{shown} (alternative '{alt}'): {expected}" in str(err.value), str(err.value)
        assert "None" not in str(err.value), str(err.value)
