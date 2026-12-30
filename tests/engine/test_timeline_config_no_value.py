"""What ``TimelineConfig`` makes of a null, an empty map, a null inside a map and date-time keys.

``docs/excel_interface.md`` offers ``(null)`` and ``(empty)`` to cancel the value of a lower alternative: they are no
value, and a null inside a map is no entry.  Every case is ``tests/fixtures/tests.json`` with the chain init, west,
coal: the solve ``y2020_2day_dispatch`` uses the timeset ``2day`` (48 steps from t0001) on the timeline ``y2020``
(t0001 .. t0072, 1 h each).
"""
from __future__ import annotations

import datetime

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._timeline import TimelineConfig
from tests.db_utils import b64, b64_map
from tests.engine._unit_db import PLANT_CHAIN, make_db, run

NULL, EMPTY = b64(None), b64_map({}, None)


def _db(tmp_path_factory, *rows: list) -> tuple[str, str]:
    return make_db(tmp_path_factory, alt="top", values=list(rows), base_chain=PLANT_CHAIN)


def _load(tmp_path_factory, *rows: list) -> TimelineConfig:
    return TimelineConfig.load_from_db_url(*_db(tmp_path_factory, *rows))


def _nested(rows: dict) -> list:
    """A map ``time -> map``."""
    return b64({"index_type": "str", "index_name": "time", "data": [
        [key, {"type": "map", "index_type": "str", "index_name": "time", "data": [[k, v] for k, v in inner.items()]}]
        for key, inner in rows.items()]}, "map")


@pytest.mark.parametrize("cleared", [NULL, EMPTY], ids=["null", "empty"])
def test_a_cleared_value_gives_no_entry(tmp_path_factory, cleared) -> None:
    config = _load(tmp_path_factory,
                   ["timeset", "2day", "timeset_duration", cleared],
                   ["timeset", "2day", "timeset_weights", cleared],
                   ["timeset", "2day", "representative_period_weights", cleared],
                   ["solve", "y2020_2day_dispatch", "new_stepduration", NULL],
                   ["timeline", "y2020", "timestep_duration", cleared])
    assert "2day" in config.timesets and config.timesets__timeline["2day"] == "y2020"
    assert "2day" not in config.timeset_durations
    assert (config.timeset_weights, config.rp_weights, config.new_step_durations, config.timelines) == ({}, {}, {}, {})


def test_a_null_inside_a_map_is_no_entry(tmp_path_factory) -> None:
    config = _load(tmp_path_factory,
                   ["timeset", "2day", "timeset_duration", b64_map({"t0049": None, "t0001": 24.0}, None)],
                   ["timeset", "2day", "timeset_weights", b64_map({"t0001": None, "t0002": 2.0}, "time")],
                   ["timeset", "5weeks", "timeset_weights", b64_map({"t0001": None}, "time")],
                   ["timeset", "2day", "representative_period_weights",
                    _nested({"t0049": {}, "t0001": {"t0025": None, "t0001": 1.0}, "t0025": {"t0001": 0.25, "t0025": 0.75}})])
    assert config.timeset_durations["2day"] == [("t0001", 24.0)]
    assert config.timeset_weights == {"2day": {"t0002": 2.0}}
    assert config.rp_weights == {"2day": {"t0001": {"t0001": 1.0}, "t0025": {"t0001": 0.25, "t0025": 0.75}}}


def test_a_null_step_length_is_an_error(tmp_path_factory) -> None:
    hours = {f"t{i:04d}": 1.0 for i in range(1, 73)} | {"t0010": None}
    with pytest.raises(FlexToolConfigError, match=r"^timeline 'y2020': timestep_duration .* t0010\."):
        _load(tmp_path_factory, ["timeline", "y2020", "timestep_duration", b64_map(hours, "time")])


@pytest.mark.parametrize("cleared", [NULL, EMPTY], ids=["null", "empty"])
def test_the_input_checks_see_the_same_time_structure(tmp_path_factory, cleared) -> None:
    """The input checks and the engine's reader leave out the same values: a timeset without blocks has no duration,
    and no timeline has one.  The null inside ``period_timeset`` is no period."""
    from flextool.engine.input._spinedb_reader import SpineDbReader
    from flextool.engine.preprocess.params._per_solve_sets import time_structure_from_source
    from flextool.input_data import load_input
    from flextool.input_derivation._validators._time_facts import time_structure
    from flextool.spinedb_backend import SpineDBBackend, time_structure_from_backend

    solve = "y2020_2day_dispatch"
    url, scenario = _db(tmp_path_factory,
                        ["timeset", "2day", "timeset_duration", cleared],
                        ["timeline", "y2020", "timestep_duration", cleared],
                        ["solve", solve, "realized_periods", cleared if cleared is NULL else b64([])],
                        ["solve", solve, "period_timeset", b64_map({"p2019": None, "p2020": "2day"})])
    backend = SpineDBBackend(url, scenario)
    try:
        checks = time_structure_from_backend(backend)
    finally:
        backend.close()
    for structure in (checks, time_structure(load_input(url, scenario)),
                      time_structure_from_source(SpineDbReader(url, scenario))):
        assert structure.period_timeset[solve] == [("p2020", "2day")]
        assert "2day" not in structure.timesets_with_duration and "5weeks" in structure.timesets_with_duration
        assert structure.n_timelines == 0
        assert solve not in structure.realized_periods


@pytest.mark.solver
def test_date_time_keys_run_as_the_same_keys_in_text(tmp_path_factory) -> None:
    """72 hourly steps from 2020-01-01, a block of 48 of them, demand 100, 101, ... MW: the steps are the ISO texts, and
    the solve is that of the text keys."""
    start = datetime.datetime(2020, 1, 1)
    stamps = [(start + datetime.timedelta(hours=h)).isoformat() for h in range(72)]
    results = []
    for index_type in ("str", "date_time"):
        def by_stamp(values: list, name: str = "time", index_type: str = index_type) -> list:
            return b64({"index_type": index_type, "index_name": name, "data": [list(r) for r in zip(stamps, values)]}, "map")

        url, scenario = _db(tmp_path_factory,
                            ["timeline", "y2020", "timestep_duration", by_stamp([1.0] * 72)],
                            ["timeset", "2day", "timeset_duration", by_stamp([48.0], "x")],
                            ["timeset", "5weeks", "timeset_duration", by_stamp([4.0], "x")],
                            ["node", "west", "inflow", by_stamp([-100.0 - h for h in range(72)])])
        config = TimelineConfig.load_from_db_url(url, scenario)
        assert config.timelines["y2020"] == [(stamp, 1.0) for stamp in stamps]
        assert config.timeset_durations["2day"] == [("2020-01-01T00:00:00", 48.0)]
        (step,) = run(tmp_path_factory, url, scenario).values()
        assert step.flex_data.dt["t"].cast(str).to_list() == stamps[:48]
        results.append(step.solution.obj)
    assert results[0] == results[1] > 0
