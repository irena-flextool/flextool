"""Time-series keys that are not time steps of any timeline (#205).

The readers join a time series with the solve's time steps, so a key that is not a time step of a timeline was
dropped without a word.  ``validate_time_series_keys`` (``input_derivation.run``, once per run) now warns about such
keys (one line per class and parameter) and stops the run when none of a value's time keys is on a timeline.  The
model is unchanged: the objectives are those measured before the check (the values are dropped as before).

Databases are ``tests/fixtures/tests.json`` + one override alternative on the chain ``init, west, coal`` (timeline
``y2020`` = t0001..t0072, 1 h steps; ``west.inflow`` hourly over t0001..t0072).  Key counts worked out by hand:
- 3 h timeline t0001, t0004, ..., t0070 (24 steps) with the hourly inflow: 72 - 24 = 48 keys are off, the first
  t0002, t0003, t0005, t0006, t0008;
- the hourly inflow plus t0073..t0080: 8 of 80 keys are off, the first t0073..t0077.
"""
from __future__ import annotations

import base64
import json

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import BASE_FIXTURE_JSON, PLANT_CHAIN, b64, make_db, run


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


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

# W-0309's details (the debug log): the parameter, then the keys.
WARN_A = ("node.inflow: 48 of 72 distinct time keys are not time steps of any timeline (t0002, t0003, t0005, t0006, "
          "t0008 and 43 more). Timeline 'y2020': 24 steps, t0001 .. t0070.")
WARN_C = ("node.inflow: 8 of 80 distinct time keys are not time steps of any timeline (t0073, t0074, t0075, t0076, "
          "t0077 and 3 more). Timeline 'y2020': 72 steps, t0001 .. t0072.")


def _off_timeline(got) -> list[tuple[list[str], str]]:
    """The W-0309 calls of ``node.inflow``: ``(names, details)``."""
    return [(call.names, call.details.get("", "")) for call in got.calls
            if call.code == "W-0309" and call.fmt.get("parameter") == "node.inflow"]


def _db(tmp_path_factory, alt: str, values: list) -> tuple[str, str]:
    return make_db(tmp_path_factory, alt=alt, values=values, base_chain=PLANT_CHAIN)


def _validate(url: str, scenario: str) -> None:
    from flextool.input_derivation._validators import validate_time_series_keys
    from flextool.spinedb_backend import SpineDBBackend

    with SpineDBBackend(url, scenario) as backend:
        validate_time_series_keys(backend)


@pytest.mark.parametrize("alt, values, warning, objective", [
    ("b205_a_hourly_on_3h", TIMELINE_3H + [["node", "west", "inflow", _map(HOURLY)]], WARN_A, 92_235_500.0),
    ("b205_c_extra_keys", [["node", "west", "inflow", _map(EXTRA)]], WARN_C, 1_144_037_750.0),
    ("b205_b_nsd_extra_keys", [NSD3, ["node", "west", "inflow", _map(EXTRA)]], WARN_C, 1_136_436_625.0),
])
def test_off_timeline_keys_warn_once(tmp_path_factory, alt, values, warning, objective) -> None:
    with capture_coded() as got:
        steps = run(tmp_path_factory, *_db(tmp_path_factory, alt, values))
    assert _off_timeline(got) == [(["west"], warning)]
    assert list(steps.values())[-1].solution.obj == pytest.approx(objective, rel=1e-9)


def test_rolling_solve_warns_once(tmp_path_factory) -> None:
    rolling = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
               ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(24.0, "float")],
               ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(12.0, "float")]]
    with capture_coded() as got:
        steps = run(tmp_path_factory, *_db(tmp_path_factory, "b205_rolling",
                                           rolling + [["node", "west", "inflow", _map(EXTRA)]]))
    assert len(steps) > 1
    assert _off_timeline(got) == [(["west"], WARN_C)]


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


def test_series_on_a_timeline_of_another_scenario_warns(tmp_path_factory) -> None:
    """Timeline ``y2030`` has its timestep_duration only in alternative ``b205_other_tl``, which this scenario does
    not include: a series keyed on its steps is data of another scenario -> a warning, not an error."""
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
    assert got.names("W-0308", parameter="node.inflow") == ["west"]
    assert got.detail("W-0308", "west") == (
        "alternative 'b205_on_other_tl': keys (h0001, h0002, h0003 ...) are time steps of timeline 'y2030' "
        "(alternative 'b205_other_tl'), not a timeline of this scenario")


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


def test_unnamed_stochastic_map_off_time_key_warns(tmp_path_factory) -> None:
    def level(data):
        return {"type": "map", "index_type": "str", "data": data}
    times = level([[k, v] for k, v in HOURLY] + [["t0099", 1.0]])
    stoch = b64({"index_type": "str", "data": [["upper", level([["t0001", times]])]]}, "map")
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, "b205_stochastic_off", [["node", "west", "inflow", stoch]]))
    [(names, details)] = _off_timeline(got)
    assert names == ["west"] and "1 of 73 distinct time keys are not time steps of any timeline (t0099)" in details


def _datetime_steps(first_hour: int, n: int) -> list[str]:
    return [f"2050-01-{1 + h // 24:02d}T{h % 24:02d}:00:00" for h in range(first_hour, first_hour + n)]


@pytest.mark.parametrize("start, warning", [
    ("2050-01-01T00:00:00", None),
    # one hour later: the last stamp 2050-01-04T00:00:00 is past the 72-step timeline
    ("2050-01-01T01:00:00", "1 of 72 distinct time keys are not time steps of any timeline (2050-01-04T00:00:00)"),
])
def test_datetime_map_on_a_datetime_timeline(tmp_path_factory, start, warning) -> None:
    """A map indexed by date-time stamps (written ``2050-01-01 00:00``) on a timeline whose steps are ISO stamps: the
    stamps are compared as dates."""
    # a second timeline (the other series of the chain stay on y2020's t0001..t0072)
    timeline = [["timeline", "y2050", "timestep_duration", _map([[s, 1.0] for s in _datetime_steps(0, 72)])]]
    first = int(start[11:13])
    series = b64({"index_type": "date_time", "index_name": "time", "data": [
        [stamp.replace("T", " ")[:16], v] for stamp, (_k, v) in zip(_datetime_steps(first, 72), HOURLY)]}, "map")
    with capture_coded() as got:
        _validate(*make_db(tmp_path_factory, alt=f"b205_ts_{start[11:13]}", base_chain=PLANT_CHAIN,
                           values=timeline + [["node", "west", "inflow", series]],
                           entities=[["timeline", "y2050", None]]))
    if warning is None:
        assert got.codes() == [], got.codes()
    else:
        [(names, details)] = _off_timeline(got)
        assert names == ["west"] and details.startswith(f"node.inflow: {warning}"), details


def test_timeset_weight_on_a_start_that_is_not_a_step_warns(tmp_path_factory) -> None:
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, "b205_weights", [
            ["timeset", "2day", "timeset_weights", _map([["t0001", 0.5], ["x0001", 0.5]])]]))
    assert got.names("W-0309", parameter="timeset.timeset_weights") == ["2day"]
    assert got.detail("W-0309", "").startswith(
        "timeset.timeset_weights: 1 of 2 distinct time keys are not time steps of any timeline (x0001)")


@pytest.mark.parametrize("extra, warning", [
    ([], None),
    # one key past the end: the period key p2020 is not a time key
    ([["t0073", 1.0]], "1 of 73 distinct time keys are not time steps of any timeline (t0073)"),
])
def test_period_time_map(tmp_path_factory, extra, warning) -> None:
    hourly = [[k, 0.9] for k, _v in HOURLY]
    value = b64({"index_type": "str", "index_name": "period", "data": [
        ["p2020", {"type": "map", "index_type": "str", "index_name": "time", "data": hourly + extra}]]}, "map")
    with capture_coded() as got:
        _validate(*_db(tmp_path_factory, f"b205_pt_{len(extra)}", [["unit", "coal_plant", "availability", value]]))
    if warning is None:
        assert got.codes() == [], got.codes()
    else:
        assert got.names("W-0309", parameter="unit.availability") == ["coal_plant"]
        assert got.detail("W-0309", "").startswith(f"unit.availability: {warning}")


def _fast_path(raw: bytes) -> bool:
    """``_raw_keys_on_timeline`` with the periods ``p1``, the time steps ``t01`` / ``t02`` and the base words as
    ``validate_time_series_keys`` builds them."""
    from flextool.input_derivation._validators._time import _RAW_STRUCTURE, _raw_keys_on_timeline

    base = frozenset((b"t01", b"t02")) | _RAW_STRUCTURE | {b"time", b"period", b"t"}
    return _raw_keys_on_timeline(raw, frozenset((b"p1",)), base, {})


def test_fast_path_reads_the_period_key_before_each_nested_map():
    """The period key of a period x time map is the last key before the nested map's ``{"type"``: a canonical value
    (as spinedb_api writes it, ``type`` first) passes the fast path.  A nested map with ``type`` last has no such
    start, so it is parsed (False), also when its inner key ``p1`` is not a time step: the inner ``p1`` must not be
    taken for a period key, which would pass the value and miss the off key."""
    import spinedb_api as api

    canonical, _ = api.to_database(api.Map(["p1"], [api.Map(["t01", "t02"], [1.0, 2.0])]))
    assert _fast_path(canonical) is True
    type_last = (b'{"index_type": "str", "data": [["p1", {"index_type": "str", '
                 b'"data": [["t01", 1.0], ["t02", 2.0]], "type": "map"}]], "type": "map"}')
    assert _fast_path(type_last) is False
    off_inner = (b'{"index_type": "str", "data": [["p1", {"index_type": "str", '
                 b'"data": [["t01", 1.0], ["p1", 2.0]], "type": "map"}]], "type": "map"}')
    assert _fast_path(off_inner) is False
