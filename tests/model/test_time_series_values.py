"""A value stored as a Spine time series is read as the time map of its stamps.

Databases are ``tests/fixtures/tests.json`` + one override alternative on the chain ``init, west, coal`` (timeline
``y2020`` = t0001..t0072, 1 h steps, timesets ``2day`` = 48 steps from t0001 and ``5weeks``; ``west.inflow`` hourly
over t0001..t0072: the 72 values ``HOURLY``).  Expected values, by hand:

- A fixed-resolution series (start 2050-01-01T00:00, 1 h, values 0.1 / 2.0 / 1e-300) reads as the map
  ``{2050-01-01T00:00:00: 0.1, 2050-01-01T01:00:00: 2.0, 2050-01-01T02:00:00: 1e-300}`` named ``time`` (stamps as
  text, seconds included: the form of a date-time timeline's steps); a variable-resolution one keyed 2050-01-01T00:00
  and 2050-01-01T03:00 reads as those two stamps; a map whose branch ``b1`` holds the fixed series reads as a two-level
  map with that inner map.  A series that repeats or ignores the year stays a time series (the value-type check
  refuses it, naming the reason).
- The model on y2020 renamed to the stamps 2050-01-01T00:00:00 .. 2050-01-03T23:00:00 (the timesets' keys renamed
  alike): ``west.inflow`` as a fixed-resolution series from 2050-01-01T00:00 with HOURLY gives the LP of the same
  values stored as a map keyed by those stamps (MPS byte for byte).
- The same series on the t0001 timeline: none of its 72 keys is a time step, so the run stops; the message says the
  value is stored as a Spine time series and that its keys are date-time stamps while the timelines' steps are not.
"""
from __future__ import annotations

import json

import pytest
import spinedb_api as api

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.spinedb_backend._time_series_maps import read_time_series_as_maps, stored_as_time_series
from flextool.update_flextool.db_handle import open_database_mapping
from tests.engine._unit_db import PLANT_CHAIN, b64, build, make_db, run
from tests.model.test_time_series_off_timeline import HOURLY


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _stamp(hour: int) -> str:
    return f"2050-01-{1 + hour // 24:02d}T{hour % 24:02d}:00:00"


STAMPS = [_stamp(h) for h in range(72)]
_STEP = {f"t{i + 1:04d}": s for i, s in enumerate(STAMPS)}


def _packed(value) -> list:
    """A spinedb-api value in the fixture's packed form."""
    raw, kind = api.to_database(value)
    return b64(json.loads(raw), kind)


def _series(values: list[float], *, start: str = "2050-01-01T00:00", repeat=False, ignore_year=False):
    return api.TimeSeriesFixedResolution(start, "1h", values, ignore_year=ignore_year, repeat=repeat)


def _str_map(data: list) -> list:
    return b64({"index_type": "str", "index_name": "time", "data": data}, "map")


def _datetime_model() -> list:
    """y2020 and the timesets keyed by the stamps instead of t0001..t0072."""
    return [["timeline", "y2020", "timestep_duration", _str_map([[s, 1.0] for s in STAMPS])],
            ["timeset", "2day", "timeset_duration", _str_map([[_STEP["t0001"], 48.0]])],
            ["timeset", "5weeks", "timeset_duration",
             _str_map([[_STEP[t], 4.0] for t in ("t0001", "t0009", "t0013", "t0025", "t0037")])]]


def _inflow(value: list) -> list:
    return ["node", "west", "inflow", value]


def test_series_read_as_maps(tmp_path_factory) -> None:
    fixed = _series([0.1, 2.0, 1e-300])
    variable = api.TimeSeriesVariableResolution(["2050-01-01T00:00", "2050-01-01T03:00"], [1.0, 2.0], False, False)
    url, _scen = make_db(tmp_path_factory, alt="ts_read", base_chain=PLANT_CHAIN, values=[
        _inflow(_packed(fixed)),
        ["node", "heat", "inflow", _packed(variable)],
        ["node", "coal_market", "inflow", _packed(api.Map(["b1"], [fixed], index_name="branch"))],
        ["unit", "coal_plant", "availability", _packed(_series([1.0], repeat=True))],
        ["unit", "coal_chp", "availability", _packed(_series([1.0], ignore_year=True))],
    ])
    first = {"type": "map", "index_type": "str", "rank": 1, "index_name": "time",
             "data": [["2050-01-01T00:00:00", 0.1], ["2050-01-01T01:00:00", 2.0], ["2050-01-01T02:00:00", 1e-300]]}
    with open_database_mapping(url) as db:
        read_time_series_as_maps(db)
        got = {pv["entity_byname"][0]: pv for pv in db.find_parameter_values(alternative_name="ts_read")}
        raw_rows = {r.id: (r.type, r.value) for r in db.query(db.parameter_value_sq).all()}
        assert {name: pv["type"] for name, pv in got.items()} == {
            "west": "map", "heat": "map", "coal_market": "map", "coal_plant": "time_series", "coal_chp": "time_series"}
        west = json.loads(got["west"]["value"])
        assert {k: west[k] for k in ("index_type", "index_name", "data")} == {
            k: first[k] for k in ("index_type", "index_name", "data")}
        assert [k for k, _v in json.loads(got["heat"]["value"])["data"]] == ["2050-01-01T00:00:00",
                                                                             "2050-01-01T03:00:00"]
        nested = json.loads(got["coal_market"]["value"])
        assert nested["index_name"] == "branch" and nested["rank"] == 2
        assert [k for k, _v in nested["data"]] == ["b1"]
        inner = nested["data"][0][1]
        assert inner["data"] == first["data"] and inner["index_name"] == "time"
        assert raw_rows[got["west"]["id"].db_id] == ("map", got["west"]["value"])   # the engine's raw read: the same
        assert [stored_as_time_series(db, got[n]["id"]) for n in ("west", "heat", "coal_market", "coal_plant")] == [
            True, True, True, False]
    with open_database_mapping(url) as db:   # without the conversion: the stored time series
        assert db.find_parameter_values(entity_class_name="node", parameter_definition_name="inflow",
                                        alternative_name="ts_read")[0]["type"] == "time_series"


def test_series_that_repeat_or_ignore_the_year_are_refused(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="ts_flags", base_chain=PLANT_CHAIN, values=[
        _inflow(_packed(_series([v for _k, v in HOURLY], start="2020-01-01T00:00", repeat=True))),
        ["unit", "coal_plant", "availability",
         _packed(api.Map(["p2020"], [_series([1.0], ignore_year=True)], index_name="period"))],
    ])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    msg = str(err.value)
    reason = ("that repeats or ignores the year (FlexTool reads a time series as a map of its time stamps, and such "
              "a series has no single time stamp per value)")
    assert f"node 'west', parameter 'inflow' (alternative 'ts_flags'): a time series {reason}" in msg, msg
    assert f"unit 'coal_plant', parameter 'availability' (alternative 'ts_flags'): a map holding a time series " \
           f"{reason}" in msg, msg


def _first_mps(tmp_path_factory, values: list, alt: str) -> str:
    url, scen = make_db(tmp_path_factory, alt=alt, base_chain=PLANT_CHAIN, values=values)
    step = next(iter(run(tmp_path_factory, url, scen).values()))
    path = tmp_path_factory.mktemp(f"{alt}_mps") / "lp.mps"
    build(step.flex_data).write_mps(str(path), emit_names=True)
    return path.read_text(encoding="utf-8")


def test_a_series_on_a_datetime_timeline_gives_the_lp_of_the_map(tmp_path_factory) -> None:
    values = [v for _k, v in HOURLY]
    as_map = _first_mps(tmp_path_factory, _datetime_model() + [_inflow(_str_map([list(p) for p in zip(STAMPS,
                                                                                                         values)]))],
                        "ts_dt_map")
    as_series = _first_mps(tmp_path_factory, _datetime_model() + [_inflow(_packed(_series(values)))], "ts_dt_series")
    assert "2050-01-01T00:00:00" in as_map
    assert as_series == as_map


def test_a_series_on_a_t0001_timeline_stops_the_run_naming_it(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="ts_on_steps", base_chain=PLANT_CHAIN,
                        values=[_inflow(_packed(_series([v for _k, v in HOURLY])))])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    msg = str(err.value)
    assert ("node 'west' parameter 'inflow' (alternative 'ts_on_steps'): none of its 72 time keys "
            "(2050-01-01T00:00:00, 2050-01-01T01:00:00, 2050-01-01T02:00:00 ...) is a time step of a timeline. It is "
            "stored as a Spine time series, which FlexTool reads by its time stamps. Its keys are date-time stamps "
            "and the timelines' steps are not: name the time steps by date and time (2050-01-01T00:00:00, ...), or "
            "store the value as a map keyed by the time steps.") in msg, msg


def test_the_excel_export_reads_a_series_as_its_map(tmp_path_factory) -> None:
    from flextool.export_to_tabular.db_reader import read_database

    url, _scen = make_db(tmp_path_factory, alt="ts_export", base_chain=PLANT_CHAIN,
                         values=[_inflow(_packed(_series([0.1, 2.0])))])
    value = read_database(url).parameter_values[("node", ("west",), "inflow", "ts_export")]
    assert isinstance(value, api.Map) and value.index_name == "time"
    assert [str(k) for k in value.indexes] == ["2050-01-01T00:00:00", "2050-01-01T01:00:00"]
    assert list(value.values) == [0.1, 2.0]


def test_a_series_on_a_timeline_without_seconds_names_the_form(tmp_path_factory) -> None:
    """Steps written ``2050-01-01T00:00`` (the docs allow any name): the series' stamps read with seconds, so none
    is a step; the message shows both forms."""
    minutes = [s[:-3] for s in STAMPS]
    model = [["timeline", "y2020", "timestep_duration", _str_map([[s, 1.0] for s in minutes])],
             ["timeset", "2day", "timeset_duration", _str_map([[minutes[0], 48.0]])],
             ["timeset", "5weeks", "timeset_duration", _str_map([[minutes[i], 4.0] for i in (0, 8, 12, 24, 36)])]]
    url, scen = make_db(tmp_path_factory, alt="ts_minutes", base_chain=PLANT_CHAIN,
                        values=model + [_inflow(_packed(_series([v for _k, v in HOURLY])))])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    msg = str(err.value)
    assert ("It is stored as a Spine time series, which FlexTool reads by its time stamps. Its stamps are read as "
            "'2050-01-01T00:00:00' and the timelines' steps are written as '2050-01-01T00:00': name the steps in the "
            "full form (seconds included).") in msg, msg


def test_a_series_on_a_parameter_that_cannot_vary_over_time_says_so(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="ts_period_only", base_chain=PLANT_CHAIN,
                        values=[["unit", "coal_plant", "startup_cost", _packed(_series([123.0] * 3))]])
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    assert ("unit 'coal_plant', parameter 'startup_cost' (alternative 'ts_period_only'): the value is stored as a "
            "Spine time series (a time-varying value), but startup_cost cannot vary over time.") in str(err.value), \
        str(err.value)


def test_the_excel_export_names_a_series_it_cannot_write(tmp_path_factory, capsys) -> None:
    from flextool.export_to_tabular.db_reader import read_database

    url, _scen = make_db(tmp_path_factory, alt="ts_export_left", base_chain=PLANT_CHAIN,
                         values=[_inflow(_packed(_series([1.0, 2.0], repeat=True))),
                                 ["node", "heat", "inflow", _packed(_series([0.5]))]])
    capsys.readouterr()
    contents = read_database(url)
    assert ("node", ("west",), "inflow", "ts_export_left") not in contents.parameter_values
    assert ("node", ("heat",), "inflow", "ts_export_left") in contents.parameter_values
    assert ("Warning: 1 value(s) stored as a Spine time series that repeats or ignores the year are not exported "
            "(FlexTool cannot read them): node west inflow (alternative 'ts_export_left').") in capsys.readouterr().out


def test_many_series_are_read_through_several_chunks(tmp_path_factory, monkeypatch) -> None:
    """The converted texts are bound in chunks (SQLite's text limit); with a chunk of 1 character each value is its
    own chunk, and every one still reads as its map, also on a second open of the unchanged file."""
    from flextool.spinedb_backend import _time_series_maps

    monkeypatch.setattr(_time_series_maps, "_CHUNK_CHARS", 1)
    monkeypatch.setattr(_time_series_maps, "_LAST_FILE", [])
    url, _scen = make_db(tmp_path_factory, alt="ts_chunks", base_chain=PLANT_CHAIN, values=[
        ["node", node, "inflow", _packed(_series([float(i), 2.0 * i]))] for i, node in enumerate(("west", "heat"), 1)])
    for _open in range(2):
        with open_database_mapping(url) as db:
            read_time_series_as_maps(db)
            got = {pv["entity_byname"][0]: json.loads(pv["value"])["data"]
                   for pv in db.find_parameter_values(alternative_name="ts_chunks")}
        assert got == {"west": [["2050-01-01T00:00:00", 1.0], ["2050-01-01T01:00:00", 2.0]],
                       "heat": [["2050-01-01T00:00:00", 2.0], ["2050-01-01T01:00:00", 4.0]]}
    assert len(_time_series_maps._LAST_FILE[2]) == 2
