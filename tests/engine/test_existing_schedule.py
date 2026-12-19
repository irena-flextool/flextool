"""A per-period ``existing`` (``number_of_existing_storages``) is the existing capacity of each period, a schedule that
lifetime and age never cut; a constant ``existing`` is aged and ends at its end of life; ``lifetime_method`` defaults
to ``reinvest_choice``, and without a ``lifetime_technical`` the capacity never ends.

Built from ``tests/fixtures/tests.json`` (alternatives init, west, wind, coal; ``tests/engine/test_end_of_life_method``
has the solve): the solve ``life_L`` holds p2020, p2025, p2030 representing 5, 5 and 10 years, so their run years are
0, 5, 10, the horizon ends at 20 and the seams are {0, 5, 10, 20}.  coal_plant has 500 MW existing (no unit size).
The life: ``lifetime_technical`` 12, ``age_at_model_start`` 3, ``end_of_life_method`` next_seam: a constant existing
starts at y_on = 0 − 3 = −3 and ends at Y = −3 + 12 = 9, rounded to the next seam 10: in service in p2020 and p2025,
gone in p2030.  Expected values, by hand:

* A — existing {p2020: 500, p2025: 300, p2030: 200}, reinvest_choice: the schedule 500 / 300 / 200 (before: the end
  of life cut p2030 to 0); the age is not used (W-0596 names coal_plant).
* B — A with reinvest_automatic, invest_cost 400: 500 / 300 / 200 and no replacement priced (before: the 200 MW of
  p2030 were a replacement, the existing plant ending at 10).
* C — existing {p2020: 500, p2030: 200}: p2025 has no value, an error naming the unit, the parameter, p2025 and the
  solve (before: 0 MW in p2025).
* D — existing {p2020: 100, p2025: 500, p2030: 500}, reinvest_choice: 100 / 500 / 500 (before: the 400 MW added in
  p2025 took the age and ended at 10 with the rest).
* H — A with invest_method retire_period and net_salvage_value 100: a retirement in p2020 counts in every later
  period to the horizon (the schedule never ends), so it is at most min(500, 300, 200) = 200 (before: the window
  ended at 10, min(500, 300) = 300).  A retire_min_period of 201 in p2020 is more than p2030 holds (an error naming
  p2030); 200 solves, retires the 200 MW in p2020 and leaves 300 − 200 = 100 MW in p2025 and 200 − 200 = 0 in
  p2030.  No salvage: a schedule is exogenous, so the retirement coefficient has no net_salvage_value term.
* I — constant 500 without a lifetime_method in a database of the new form (the schema default reinvest_choice):
  500 / 500 / 0 (the constant ends at 10; before, the default reinvest_automatic replaced it: 500 / 500 / 500).
* J — constant 500, reinvest_choice, no lifetime_technical: never ends, 500 / 500 / 500 (before: an input error).
* K — a built-in round_trip storage S on west with number_of_existing_storages {2, 1, 1}, unit_size_energy 10,
  unit_size_flow 5 and A's life: energy 20 / 10 / 10 MWh, flow 10 / 5 / 5 MW (before: 20 / 10 / 0 and 10 / 5 / 0);
  W-0596 names the storage once, as S.
* L — A, and K, with life_extension_cost 100 and life_extension_years 10: a schedule has no end of life, so nothing is
  extended (the capacity stays A's / K's schedule, no extension cohort) and W-0643 names coal_plant, and the storage
  once as S.
* M — A in a database upgraded to data version 86, with the markers ``existing_schedule`` (coal_plant, a storage
  not in the model) and ``lifetime_method_written`` (writes: coal_plant in sched_m, a unit not in the model; undecided:
  wind_plant in wind for this scenario, in west for another one): W-0644 names coal_plant, whose constant existing
  would have ended at Y = 9, rounded to the next seam 10 = p2030 (out of service from p2030); W-0642 names unit
  coal_plant (written in sched_m) and unit wind_plant (not written in wind); the entities not in the model and the
  other scenario's row are not named.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import BASE_FIXTURE_JSON, PLANT, RunCache, b64, b64_auto, unitsize, utf8
from tests.engine.test_end_of_life_method import CHAIN, PERIODS, SOLVE, _map, capacity, model_solves, solve_values

pytestmark = pytest.mark.solver

SCHEDULE = {"p2020": 500.0, "p2025": 300.0, "p2030": 200.0}
SCHEMA_JSON = Path(__file__).resolve().parents[2] / "flextool" / "schemas" / "spinedb_schema.json"

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


def _life(method: str | None = "reinvest_choice", *, entity: str = PLANT, cls: str = "unit",
          life: float | None = 12.0, age: float | None = 3.0) -> list:
    """The life values of ``entity``: ``lifetime_method`` (none when ``None``), ``lifetime_technical``,
    ``age_at_model_start`` and ``end_of_life_method`` next_seam."""
    out = [[cls, entity, "end_of_life_method", b64("next_seam", "str")]]
    if method is not None:
        out.append([cls, entity, "lifetime_method", b64(method, "str")])
    if life is not None:
        out.append([cls, entity, "lifetime_technical", b64(life, "float")])
    if age is not None:
        out.append([cls, entity, "age_at_model_start", b64(age, "float")])
    return out


def _existing(values: dict[str, float] | float) -> list:
    value = _map(values) if isinstance(values, dict) else b64(float(values), "float")
    return [["unit", PLANT, "existing", value]]


def _steps(tmp_path_factory, alt: str, values: list, *, entities: list | None = None,
           fixture_json: Path = BASE_FIXTURE_JSON, invest: list[str] | None = None) -> dict:
    steps, _, _ = _RUNS.get(tmp_path_factory, alt=alt,
                            values=[model_solves([SOLVE])] + solve_values(invest=invest) + values,
                            base_chain=CHAIN, entities=[["solve", SOLVE, None]] + (entities or []),
                            fixture_json=fixture_json)
    return steps


def _step(tmp_path_factory, alt: str, values: list, **kwargs):
    (step,) = _steps(tmp_path_factory, alt, values, **kwargs).values()
    return step


def _plant_rows(param) -> dict[str, float]:
    """``{period: value}`` of coal_plant's rows of a ``(e, d)`` Param (``{}`` without one)."""
    if param is None:
        return {}
    frame = utf8(param.frame if isinstance(param.frame, pl.DataFrame) else param.frame.collect())
    frame = frame.filter(pl.col("e") == PLANT)
    return dict(zip(frame["d"].to_list(), frame["value"].to_list()))


def test_schedule_is_not_cut_by_lifetime_and_age(tmp_path_factory, coded_log) -> None:
    coded_log()
    step = _step(tmp_path_factory, "sched_a", _existing(SCHEDULE) + _life())
    printed = coded_log()
    assert capacity(step) == SCHEDULE
    assert "age ignored: existing capacity is given per period ('coal_plant') [W-0596]" in printed
    assert "W-0596 coal_plant: unit: existing is given per period" in printed


def test_schedule_under_reinvest_automatic_has_no_replacement(tmp_path_factory) -> None:
    from flextool.engine.preprocess.params._cohorts import KIND_GENERATION
    from flextool.engine.preprocess.params._run_calendar import RUN_EXISTING_COHORT_KEY
    step = _step(tmp_path_factory, "sched_b", _existing(SCHEDULE) + _life("reinvest_automatic")
                 + [["unit", PLANT, "invest_cost", b64(400.0, "float")]])
    assert capacity(step) == SCHEDULE
    assert _plant_rows(step.flex_data.ed_existing_replacement) == {}
    run_cohorts = step.flex_data_provider.get(RUN_EXISTING_COHORT_KEY)
    generations = run_cohorts.filter((pl.col("kind") == KIND_GENERATION) & (pl.col("e").cast(pl.Utf8) == PLANT))
    assert generations.height == 0


def test_schedule_missing_a_period_is_an_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _steps(tmp_path_factory, "sched_c", _existing({"p2020": 500.0, "p2030": 200.0}) + _life())
    text = str(err.value)
    assert "unit 'coal_plant', parameter 'existing'" in text
    assert "period(s) p2025 used by solve 'life_L'" in text


def test_capacity_a_schedule_adds_has_no_age(tmp_path_factory) -> None:
    step = _step(tmp_path_factory, "sched_d", _existing({"p2020": 100.0, "p2025": 500.0, "p2030": 500.0}) + _life())
    assert capacity(step) == {"p2020": 100.0, "p2025": 500.0, "p2030": 500.0}


def _retire(minimum: float) -> list:
    return [["unit", PLANT, "invest_method", b64("retire_period", "str")],
            ["unit", PLANT, "retire_max_period", b64(float("inf"), "float")],  # no limit (as a missing one was)
            ["unit", PLANT, "net_salvage_value", b64(100.0, "float")],
            ["unit", PLANT, "retire_min_period", _map({"p2020": minimum, "p2025": 0.0, "p2030": 0.0})]]


def test_schedule_retires_to_the_horizon_without_salvage(tmp_path_factory) -> None:
    values = _existing(SCHEDULE) + _life()
    with pytest.raises(FlexToolConfigError) as err:
        _steps(tmp_path_factory, "sched_h_over", values + _retire(201.0), invest=PERIODS)
    assert "coal_plant must have retired at least 201 (retire_min_period of this and earlier periods) by p2030" in (
        str(err.value))
    step = _step(tmp_path_factory, "sched_h", values + _retire(200.0), invest=PERIODS)
    assert _plant_rows(step.flex_data.ed_divest_salvage) == {}
    retired = utf8(step.solution.value("v_divest_p")).filter(pl.col("p") == PLANT)
    size = unitsize(step, PLANT)  # MW per unit of v_divest_p
    by_period = {d: v * size for d, v in zip(retired["d"].to_list(), retired["value"].to_list())}
    assert by_period["p2020"] == pytest.approx(200.0)
    assert sum(by_period.values()) == pytest.approx(200.0)


def _new_form_fixture(tmp_path_factory) -> Path:
    """``tests.json`` with the ``lifetime_method`` definitions (default and description) of ``spinedb_schema.json``,
    as a database of the new form has them."""
    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))
    new = {(row[0], row[1]): row for row in schema["parameter_definitions"] if row[1] == "lifetime_method"}
    data = json.loads(BASE_FIXTURE_JSON.read_text(encoding="utf-8"))
    for row in data["parameter_definitions"]:
        if (row[0], row[1]) in new:
            ref = new[(row[0], row[1])]
            row[2] = b64(ref[2], "str")
            row[4] = ref[4]
    path = tmp_path_factory.mktemp("new_form") / "tests_new_form.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_new_default_lets_a_constant_existing_end(tmp_path_factory) -> None:
    schema = json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))
    defaults = {row[0]: row[2] for row in schema["parameter_definitions"] if row[1] == "lifetime_method"}
    assert defaults == {"unit": "reinvest_choice", "connection": "reinvest_choice", "storage": "reinvest_choice"}
    step = _step(tmp_path_factory, "sched_i", _existing(500.0) + _life(None),
                 fixture_json=_new_form_fixture(tmp_path_factory))
    assert capacity(step) == {"p2020": 500.0, "p2025": 500.0, "p2030": 0.0}


def test_without_lifetime_the_capacity_never_ends(tmp_path_factory) -> None:
    step = _step(tmp_path_factory, "sched_j", _existing(500.0) + _life(life=None, age=None))
    assert capacity(step) == {"p2020": 500.0, "p2025": 500.0, "p2030": 500.0}


def test_storage_schedule_follows_the_count(tmp_path_factory, coded_log) -> None:
    coded_log()
    entities = [["storage", "S", None], ["storage__node", ["S", "west"], None]]
    raw = {"storage_method": "round_trip_combined_limit", "efficiency": 0.81, "unit_size_energy": 10.0,
           "unit_size_flow": 5.0, "number_of_existing_storages": _map({"p2020": 2.0, "p2025": 1.0, "p2030": 1.0})}
    values = [["storage", "S", k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items()]
    step = _step(tmp_path_factory, "sched_k", values + _life(entity="S", cls="storage"), entities=entities)
    printed = coded_log()
    assert capacity(step, "S|state") == {"p2020": 20.0, "p2025": 10.0, "p2030": 10.0}
    assert capacity(step, "S|flow") == {"p2020": 10.0, "p2025": 5.0, "p2030": 5.0}
    assert "age ignored: existing capacity is given per period ('S') [W-0596]" in printed
    assert printed.count("[W-0596]") == 1


EXTENSION = {"life_extension_cost": 100.0, "life_extension_years": 10.0}


def _extension_cohorts(step, entity: str) -> int:
    from flextool.engine.preprocess.params._cohorts import KIND_EXTEND
    cohort = step.flex_data.cohort
    if cohort is None:
        return 0
    return cohort.filter((pl.col("kind") == KIND_EXTEND) & (pl.col("e").cast(pl.Utf8) == entity)).height


def test_life_extension_of_a_schedule_is_named(tmp_path_factory, coded_log) -> None:
    coded_log()
    values = _existing(SCHEDULE) + _life() + [["unit", PLANT, k, b64(v, "float")] for k, v in EXTENSION.items()]
    step = _step(tmp_path_factory, "sched_l", values, invest=PERIODS)
    printed = coded_log()
    assert capacity(step) == SCHEDULE
    assert _extension_cohorts(step, PLANT) == 0
    assert "life extension not used: existing capacity is given per period ('coal_plant') [W-0643]" in printed
    assert "W-0643 coal_plant: unit: existing is given per period, so it has no end of life to extend" in printed


def test_life_extension_of_a_storage_schedule_names_the_storage(tmp_path_factory, coded_log) -> None:
    coded_log()
    entities = [["storage", "S", None], ["storage__node", ["S", "west"], None]]
    raw = {"storage_method": "round_trip_combined_limit", "efficiency": 0.81, "unit_size_energy": 10.0,
           "unit_size_flow": 5.0, "number_of_existing_storages": _map({"p2020": 2.0, "p2025": 1.0, "p2030": 1.0}),
           **EXTENSION}
    values = [["storage", "S", k, v if isinstance(v, list) else b64_auto(v)] for k, v in raw.items()]
    step = _step(tmp_path_factory, "sched_l_storage", values + _life(entity="S", cls="storage"), entities=entities,
                 invest=PERIODS)
    printed = coded_log()
    assert capacity(step, "S|state") == {"p2020": 20.0, "p2025": 10.0, "p2030": 10.0}
    assert "life extension not used: existing capacity is given per period ('S') [W-0643]" in printed
    assert printed.count("[W-0643]") == 1
    assert "W-0643 S: storage: number_of_existing_storages is given per period, so it has no end of life to extend" in (
        printed)


def test_upgrade_notices_name_the_schedule_and_the_written_methods(tmp_path_factory) -> None:
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.db_migration import BEHAVIOUR_CHANGE_MARKER_PREFIX
    from tests._support.coded_warnings import capture_coded
    from tests.engine._unit_db import make_db, run

    url, scenario = make_db(tmp_path_factory, alt="sched_m",
                            values=[model_solves([SOLVE])] + solve_values() + _existing(SCHEDULE) + _life(),
                            base_chain=CHAIN, entities=[["solve", SOLVE, None]])
    markers = {"existing_schedule": {"since": 86, "entities": ["coal_plant", "not_here"]},
               "lifetime_method_written": {"since": 86,
                                           "writes": [["unit", PLANT, "sched_m"], ["unit", "not_here", "A"]],
                                           "undecided": [["unit", "wind_plant", "wind", [scenario]],
                                                         ["unit", "wind_plant", "west", ["other"]]]}}
    with open_database_mapping(url) as db:
        for change_id, value in markers.items():
            db.add_item("metadata", name=BEHAVIOUR_CHANGE_MARKER_PREFIX + change_id, value=json.dumps(value))
        db.commit_session("upgrade markers")
    with capture_coded() as got:
        run(tmp_path_factory, url, scenario)
    assert got.names("W-0644") == [PLANT]
    assert "coal_plant: a constant existing would have been out of service from p2030." in got.detail("W-0644", "")
    assert got.names("W-0642") == ["unit coal_plant", "unit wind_plant"]
    assert ("unit coal_plant (written in sched_m); unit wind_plant (not written in wind: set lifetime_method)."
            in got.detail("W-0642", ""))
