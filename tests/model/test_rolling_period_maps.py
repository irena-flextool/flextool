"""Rolling, nested and stochastic sub-solves read every shape of a time-dependent parameter as a single solve does.

A roll of a ``rolling_window`` solve and a per-period sub-solve of a nested investment are windows of the parent
solve, so a value given as a constant, a period map ``{d: v}``, a time map ``{t: v}`` or a period x time map
``{d: {t: v}}`` must reach them at every ``(d, t)`` of the window.  The parameters: the efficiency family of units
and connections (``efficiency``, ``min_load``, ``efficiency_at_min_load``, ``availability``), a storage's
``availability`` and ``self_discharge_loss``, the node penalties and profiles.

These sub-solves skip the DB-direct ``apply_derived_*`` passes and keep the CSV seeds of the per-solve emit for the
efficiency family.  They have lost values there: a period map or a period x time map of ``efficiency`` was in none of
the emit's input frames (``pd_process``, ``pdt_process``), so the unit ran at efficiency 1, and a period-keyed profile
read as 0.  On a stochastic roll a period x time map has rows for the period only: a forecast's period takes them.

The expected values are the ones written into the database (:func:`_authored`) and the formulas of
docs/reference/units.md at them: slope 1/η of a constant efficiency; with ``min_load_efficiency`` (η at full load, η_min
at the minimum load m) section m (1/η_min - 1/η) / (1 - m) and slope 1/η - section.

A silent-``x`` **time** map of one of these parameters, or of a node penalty / availability / self-discharge /
storage reference value or an other_operational_cost, must not leak its timestep names into the period specs
(``pd_process``, ``pd_node``, ``pd_process_sink``, ``pd_process_source``) or the period universe (``periodAll``).

Vehicles (databases built from JSON, never a checked-in ``.sqlite``):
- the week ``1week_rolling`` (``_weekly_rolling.py``) in three rolls: without forecasts as rolls and as one solve, and
  with the forecasts of ``1_week_rolling_wind``;
- ``invest_5weeks`` of ``tests/fixtures/tests.json`` with nested ``invest_periods``: the synthetic sub-solves
  ``invest_5weeks_<p>``, each over its period and the next;
- ``network_coal_wind_battery_co2_fullYear_availability`` of ``tests/fixtures/tests.json`` (x-labelled time
  maps of unit / connection ``availability``; one 72-step period p2020).
"""
from __future__ import annotations

import math
from collections.abc import Callable

import polars as pl
import pytest

from tests._support.coded_warnings import capture_coded
from tests.db_utils import b64_map
from tests.engine._unit_db import RunCache, b64, make_db, run, utf8
from tests.model._weekly_rolling import (
    ANALYSIS_TIMES, BRANCHES, NESTED_CHAIN, NESTED_PERIODS, NO_CHILD_SOLVES, PERIOD, ROLL_CHAIN, STOCH_NODE,
    STOCH_UNIT, STOCHASTICS_JSON, T168, TESTS_JSON, THREE_ROLLS, deterministic_rolling_json, frame, ptmap,
    run_deterministic, stoch_map,
)

_RUNS = RunCache()
#: The expected value at ``(d, t)``.
Value = Callable[[str, str], float]


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _SILENT_RUNS.clear()


# ---------------------------------------------------------------------------
# One database per mode and shape, with every parameter in that shape
#
# Modes: "rolling", "single" (the same week as one solve), "stochastic" (rolls with forecasts), "nested".
# Shapes: "constant"; "period" (a map per period); "time" and "period_time" (the same curve over the steps, in every
# period); "period_flat" (nested only: the values of "period" as a period x time map).  In the nested solve each period
# has a value of its own (PERIOD_FACTOR).

PERIOD_FACTOR = {PERIOD: 1.0, "p2020": 1.0, "p2025": 1.1, "p2030": 0.9, "p2035": 0.8}
#: The steps of timeset 5weeks.
NESTED_STEPS = [f"t{i:04d}" for first in (1, 9, 13, 25, 37) for i in range(first, first + 4)]

#: (class, entity, parameter) -> base value.  coal_plant and hydro_plant have a constant efficiency, one output and
#: two; gas_plant (efficiency 0.9 in the fixture) has min_load_efficiency.  Two profiles limit the output of a unit:
#: the period map of ``wind`` / ``wind_profile`` has no index name (Spine's silent x), that of ``gas_cap`` is labelled.
WEEK_VALUES = {
    ("unit", "coal_plant", "efficiency"): 0.5, ("unit", "hydro_plant", "efficiency"): 1.5,
    ("unit", "gas_plant", "min_load"): 0.3, ("unit", "gas_plant", "efficiency_at_min_load"): 0.6,
    ("unit", "gas_plant", "availability"): 0.8, ("connection", "link", "efficiency"): 0.7,
    ("storage", "hydro_reservoir", "availability"): 0.8, ("storage", "hydro_reservoir", "self_discharge_loss"): 0.001,
    ("node", "demand_node", "penalty_up"): 5000.0, ("node", "demand_node", "penalty_down"): 4000.0,
    ("profile", "wind", "profile"): 0.35, ("profile", "gas_cap", "profile"): 0.9}
WEEK_FIXED = [["unit", "gas_plant", "conversion_method", b64("min_load_efficiency")],
              ["unit", "gas_plant", "startup_method", b64("linear")],
              ["connection", "link", "existing", b64(100.0)],
              ["connection", "link", "transfer_method", b64("regular")],
              ["unit__node__profile", ["gas_plant", "demand_node", "gas_cap"], "profile_method", b64("upper_limit")]]
WEEK_ENTITIES = [["profile", "gas_cap", None], ["unit__node__profile", ["gas_plant", "demand_node", "gas_cap"], None]]
LINK_ENTITIES = [["connection", "link", None], ["connection__node__node", ["link", "gas_market", "coal_market"], None]]
NESTED_VALUES = {
    ("unit", "coal_plant", "efficiency"): 0.5, ("unit", "coal_plant", "min_load"): 0.3,
    ("unit", "coal_plant", "efficiency_at_min_load"): 0.4,
    ("storage", "battery", "availability"): 0.9, ("storage", "battery", "self_discharge_loss"): 0.002,
    ("node", "west", "penalty_up"): 6000.0, ("profile", "wind_profile", "profile"): 0.35}
NESTED_FIXED = [["unit", "coal_plant", "conversion_method", b64("min_load_efficiency")],
                ["unit", "coal_plant", "startup_method", b64("linear")], NO_CHILD_SOLVES]
#: The stochastic rolls with a value per step also have a stochastic-time map: demand_node's penalty_up per forecast.
FORECAST_PENALTY = dict(zip(BRANCHES, (9000.0, 8000.0, 7000.0, 6000.0)))

SHAPES = {**dict.fromkeys(("rolling", "single", "stochastic"), ("period_time", "time", "period", "constant")),
          "nested": ("period_time", "time", "period", "period_flat")}
#: The shapes that hold the same values.
TWINS = [("period_time", "time"), ("period", "constant"), ("period", "period_flat")]
#: The curve of "time" and "period_time": the factor on the base value per step, from 0.95 to about 1.05.
CURVE = {mode: {t: 0.95 + 0.0006 * i for i, t in enumerate(NESTED_STEPS if mode == "nested" else T168)}
         for mode in SHAPES}


def _packed(mode: str, shape: str, entity: str, base: float) -> list:
    periods = NESTED_PERIODS if mode == "nested" else [PERIOD]
    if shape == "constant":
        return b64(base)
    if shape == "period":
        return b64_map({d: base * PERIOD_FACTOR[d] for d in periods},
                    index_name=None if entity in ("wind", "wind_profile") else "period")
    if shape == "period_flat":
        return ptmap({d: dict.fromkeys(NESTED_STEPS, base * PERIOD_FACTOR[d]) for d in periods})
    curve = {t: base * factor for t, factor in CURVE[mode].items()}
    return b64_map(curve, "time") if shape == "time" else ptmap(dict.fromkeys(periods, curve))


def _has_forecast_penalty(mode: str, shape: str) -> bool:
    return mode == "stochastic" and shape in ("period_time", "time")


def _run(tmp_path_factory, mode: str, shape: str) -> dict:
    """The steps of *mode* with every parameter in *shape*, solved once."""
    table = NESTED_VALUES if mode == "nested" else WEEK_VALUES
    values = [[cls, entity, parameter, _packed(mode, shape, entity, base)]
              for (cls, entity, parameter), base in table.items()]
    if mode == "nested":
        steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"nested_{shape}", values=values + NESTED_FIXED,
                                base_chain=NESTED_CHAIN, fixture_json=TESTS_JSON)
        assert list(steps) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    elif mode == "stochastic":
        if _has_forecast_penalty(mode, shape):
            values = [v for v in values if v[2] != "penalty_up"] + [
                ["node", "demand_node", "penalty_up", stoch_map(FORECAST_PENALTY, ANALYSIS_TIMES, labelled=True)]]
        steps, _, _ = _RUNS.get(tmp_path_factory, alt=f"stochastic_{shape}", values=values + WEEK_FIXED + [THREE_ROLLS],
                                base_chain=ROLL_CHAIN, fixture_json=STOCHASTICS_JSON,
                                entities=WEEK_ENTITIES + LINK_ENTITIES + STOCH_UNIT + STOCH_NODE)
        # Every roll has the periods of the forecasts, but the last one, which is its jump only.
        ahead = [{d for d, _t in _steps_of(step)} - {PERIOD} for step in steps.values()]
        assert [bool(d) for d in ahead] == [True, True, False], ahead
    else:
        single = mode == "single"
        steps = run_deterministic(_RUNS, tmp_path_factory, values + WEEK_FIXED + ([] if single else [THREE_ROLLS]),
                                  single=single, entities=WEEK_ENTITIES, csv_dump=not single)
        assert len(steps) == (1 if single else 3)
    assert all(step.solution is not None for step in steps.values())
    assert mode in ("single", "nested") or all("_roll_" in name for name in steps), list(steps)
    return steps


def _steps_of(step) -> list[tuple[str, str]]:
    return list(frame(step.flex_data.dt).select("d", "t").unique().sort("d", "t").iter_rows())


def _cells(step, field: str, keys: list[str]) -> pl.DataFrame:
    """*field* on every ``(d, t)`` of the step it has a value for: sorted ``(*keys, d, t, value)``."""
    f = frame(getattr(step.flex_data, field))
    grid = frame(step.flex_data.dt).select("d", "t").unique()
    on = [c for c in ("d", "t") if c in f.columns]
    f = f.join(grid, on=on, how="inner") if on else f.join(grid, how="cross")
    f = f.select(*keys, "d", "t", pl.col("value").cast(pl.Float64)).sort(*keys, "d", "t")
    assert not f.select(*keys, "d", "t").is_duplicated().any(), f"{field}: duplicate cells"
    return f


def _authored(mode: str, shape: str, entity: str, parameter: str, d: str, t: str) -> float:
    """The value written for (d, t); a forecast's period has the values of ``period1``."""
    table = NESTED_VALUES if mode == "nested" else WEEK_VALUES
    if parameter == "penalty_up" and _has_forecast_penalty(mode, shape):
        return FORECAST_PENALTY["realized" if d == PERIOD else d.removeprefix(f"{PERIOD}_")]
    base = next(v for (_cls, e, p), v in table.items() if (e, p) == (entity, parameter))
    if shape in ("period_time", "time"):
        return base * CURVE[mode][t]
    return base * PERIOD_FACTOR[d if mode == "nested" else PERIOD]


@pytest.mark.parametrize("mode, shape", [(mode, shape) for mode, shapes in SHAPES.items() for shape in shapes])
def test_every_step_reads_the_authored_value(tmp_path_factory, mode, shape) -> None:
    """Every ``(d, t)`` of every sub-solve, the forecasts' periods too, has the value written for it."""
    def at(entity: str, parameter: str) -> Value:
        return lambda d, t: _authored(mode, shape, entity, parameter, d, t)

    def section(unit: str, full_load: Value) -> Value:
        low, m = at(unit, "efficiency_at_min_load"), at(unit, "min_load")
        return lambda d, t: m(d, t) * (1 / low(d, t) - 1 / full_load(d, t)) / (1 - m(d, t))

    def inverse(value: Value) -> Value:
        return lambda d, t: 1 / value(d, t)

    if mode == "nested":
        part_load, full_load = "coal_plant", at("coal_plant", "efficiency")
        storage, node, profiles = "battery", "west", ["wind_profile"]
        # The battery's connection keeps the constant efficiency of the fixture.
        slopes = {"battery_inverter": lambda d, t: 1 / 0.95}
    else:
        part_load, full_load = "gas_plant", lambda d, t: 0.9
        storage, node, profiles = "hydro_reservoir", "demand_node", ["wind", "gas_cap"]
        slopes = {e: inverse(at(e, "efficiency")) for e in ("coal_plant", "hydro_plant", "link")}
    part = section(part_load, full_load)
    slopes[part_load] = lambda d, t: 1 / full_load(d, t) - part(d, t)
    want = [("p_slope", "p", e, f) for e, f in slopes.items()] + [("p_section", "p", part_load, part)]
    want += [("p_node_availability", "n", storage, at(storage, "availability")),
             ("p_state_self_discharge", "n", storage, at(storage, "self_discharge_loss")),
             ("p_penalty_up", "n", node, at(node, "penalty_up"))]
    want += [("p_profile_value", "f", f, at(f, "profile")) for f in profiles]
    if mode != "nested":
        want += [("p_penalty_down", "n", node, at(node, "penalty_down")),
                 ("p_process_availability", "p", "gas_plant", at("gas_plant", "availability"))]
    for name, step in _run(tmp_path_factory, mode, shape).items():
        grid = _steps_of(step)
        for field, key, entity, value in want:
            cells = _cells(step, field, [key]).filter(pl.col(key) == entity)
            got = {(d, t): v for d, t, v in cells.select("d", "t", "value").iter_rows()}
            assert got == pytest.approx({(d, t): value(d, t) for d, t in grid}, rel=1e-9), (name, field, entity)


FIELDS = {"p_slope": ["p"], "p_section": ["p"], "p_flow_upper": ["p", "source", "sink"], "p_indirect_input_cap": ["p"],
          "p_process_availability": ["p"], "p_profile_value": ["f"], "p_node_availability": ["n"],
          "p_state_self_discharge": ["n"], "p_penalty_up": ["n"], "p_penalty_down": ["n"]}


def _assert_same(a, b, where) -> None:
    """The parameters of two steps on every entity and ``(d, t)``."""
    for field, keys in FIELDS.items():
        x, y = getattr(a.flex_data, field), getattr(b.flex_data, field)
        assert (x is None) == (y is None), (where, field)
        if x is None:
            continue
        cells = _cells(a, field, keys)
        assert cells.height > 0 and cells.equals(_cells(b, field, keys)), (where, field)


@pytest.mark.parametrize("mode, shape, twin", [(mode, *pair) for mode, shapes in SHAPES.items() for pair in TWINS
                                               if set(pair) <= set(shapes)])
def test_shapes_with_the_same_values_give_the_same_solve(tmp_path_factory, mode, shape, twin) -> None:
    """The same parameters (the input limits built from them included) and the same objective, sub-solve by
    sub-solve."""
    a, b = _run(tmp_path_factory, mode, shape), _run(tmp_path_factory, mode, twin)
    assert list(a) == list(b)
    for name in a:
        _assert_same(a[name], b[name], name)
        assert a[name].solution.obj == pytest.approx(b[name].solution.obj, rel=1e-9), name


@pytest.mark.parametrize("shape", ["period_time", "period"])
def test_a_roll_is_a_slice_of_the_single_solve(tmp_path_factory, shape) -> None:
    single, = _run(tmp_path_factory, "single", shape).values()
    for name, step in _run(tmp_path_factory, "rolling", shape).items():
        for field, keys in FIELDS.items():
            roll = _cells(step, field, keys)
            part = _cells(single, field, keys).join(roll.select("d", "t").unique(), on=["d", "t"], how="semi")
            assert roll.height > 0 and part.drop("value").equals(roll.drop("value")), (name, field)
            assert roll["value"].to_list() == pytest.approx(part["value"].to_list(), rel=1e-12), (name, field)


def test_csv_dump_shows_the_authored_node_values(tmp_path_factory, tmp_path) -> None:
    """``--csv-dump`` of a roll: ``solve_data/pdtNode.csv`` shows a period x time map of a node or storage parameter as
    the equal time map, the authored value at each (period1, t) of the roll, not the class default.  The dump is written
    as ``cmd_run_flextool`` does, from the last roll."""
    pairs = {(entity, parameter): base for (cls, entity, parameter), base in WEEK_VALUES.items()
             if cls in ("node", "storage")}
    dumps = {}
    for shape in ("period_time", "time"):
        last = list(_run(tmp_path_factory, "rolling", shape).values())[-1]
        last.flex_data_provider.snapshot_processed_inputs(tmp_path / shape)
        dump = pl.read_csv(tmp_path / shape / "solve_data" / "pdtNode.csv", infer_schema_length=0)
        cells = {(n, p, d, t): float(v) for n, p, d, t, v in dump.select("node", "param", "period", "time", "value")
                 .iter_rows() if (n, p) in pairs}
        dumps[shape] = cells
        assert cells == pytest.approx({
            (n, p, PERIOD, t): _authored("rolling", shape, n, p, PERIOD, t) for n, p in pairs for t in T168[144:]},
            rel=1e-12), shape
    assert dumps["period_time"] == dumps["time"]


# ---------------------------------------------------------------------------
# Silent-``x`` time maps stay out of the period specs and the period universe
#
# ``pd_node`` (penalty_up, penalty_down, availability, self_discharge_loss, storage_state_reference_value),
# ``pd_process`` (connection other_operational_cost), ``pd_process_sink`` and ``pd_process_source``
# (other_operational_cost) are the period twins of ``pt_*`` specs, so a silent-``x`` time map passes both filters.
# Its timestep rows must not reach the period specs (a timestep is never a period): the timesteps must not join
# ``periodAll`` and the value must equal the same map labelled ``index_name: time``.  Values (oracle):
#     west penalty_up                              {t000i: 100 + i}        (t0001 -> 101, t0072 -> 172)
#     west_east / (coal_plant, west) / (coal_plant, coal_market) other_operational_cost {t000i: 0.5 + 0.01 i}
# The vehicle itself has x-labelled time maps of unit and connection ``availability`` (``pd_process``).

TIMESTEPS_72 = T168[:72]
SILENT_PENALTY = {t: 100.0 + i for i, t in enumerate(TIMESTEPS_72, start=1)}
SILENT_VARCOST = {t: round(0.5 + 0.01 * i, 2) for i, t in enumerate(TIMESTEPS_72, start=1)}
AVAILABILITY_CHAIN = ["init", "west", "coal", "wind", "battery", "network", "co2_price", "fullYear", "availability"]


def _silent_time_values(index_name: str | None) -> list:
    return [
        ["node", "west", "penalty_up", b64_map(SILENT_PENALTY, index_name)],
        ["connection", "west_east", "other_operational_cost", b64_map(SILENT_VARCOST, index_name)],
        ["unit__outputNode", ["coal_plant", "west"], "other_operational_cost", b64_map(SILENT_VARCOST, index_name)],
        ["unit__inputNode", ["coal_plant", "coal_market"], "other_operational_cost",
         b64_map(SILENT_VARCOST, index_name)],
    ]


def _periods_seen(monkeypatch) -> list[list[str]]:
    """Every ``solve_data/periodAll_set.csv`` the per-solve emit writes from now on."""
    from flextool.engine.preprocess.emit import _per_solve

    seen: list[list[str]] = []
    orig = _per_solve._emit_singles

    def spy(provider, key, header, values):
        if key == "solve_data/periodAll_set.csv":
            seen.append(list(values))
        return orig(provider, key, header, values)

    monkeypatch.setattr(_per_solve, "_emit_singles", spy)
    return seen


_SILENT_RUNS: dict = {}


def _silent_time_run(tmp_path_factory, index_name: str | None) -> dict:
    """``{"steps", "periods", "inputs"}`` of the availability vehicle with ``_silent_time_values(index_name)``:
    the run, the ``periodAll`` of every emit, and the ``input_derivation`` frames of the four period specs."""
    if index_name not in _SILENT_RUNS:
        from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
        from flextool.input_derivation import run as input_derivation_run

        alt = f"c72_{index_name or 'x'}"
        url, scen = make_db(tmp_path_factory, alt=alt, values=_silent_time_values(index_name),
                            base_chain=AVAILABILITY_CHAIN, fixture_json=TESTS_JSON)
        provider = FlexDataProvider()
        input_derivation_run(url, provider, scenario_name=scen, work_folder=tmp_path_factory.mktemp(f"{alt}_in"))
        inputs = {k: utf8(provider.get(f"input/{k}"))
                  for k in ("pd_node", "pd_process", "pd_process_sink", "pd_process_source", "pt_process")}
        with pytest.MonkeyPatch.context() as mp:
            periods = _periods_seen(mp)
            steps = run(tmp_path_factory, url, scen)
        _SILENT_RUNS[index_name] = {"steps": steps, "periods": periods, "inputs": inputs}
    return _SILENT_RUNS[index_name]


def _only_step(case: dict):
    (step,) = case["steps"].values()
    assert frame(step.flex_data.dt)["d"].unique().to_list() == ["p2020"]
    return step


@pytest.mark.parametrize("spec", ["pd_node", "pd_process", "pd_process_sink", "pd_process_source"])
def test_silent_x_time_maps_stay_out_of_the_period_specs(tmp_path_factory, spec) -> None:
    """No row of the period spec has a timestep in its ``period`` column."""
    inputs = _silent_time_run(tmp_path_factory, None)["inputs"]
    leaked = inputs[spec].filter(pl.col("period").is_in(TIMESTEPS_72))
    assert leaked.height == 0, leaked


def test_silent_x_time_maps_stay_out_of_period_universe(tmp_path_factory) -> None:
    pt_process = _silent_time_run(tmp_path_factory, None)["inputs"]["pt_process"]
    assert pt_process.filter(pl.col("processParam") == "availability").height > 0
    seen = _silent_time_run(tmp_path_factory, None)["periods"]
    assert seen and all(v == ["p2020"] for v in seen), seen


def test_silent_x_node_penalty_time_map_reads_as_time(tmp_path_factory) -> None:
    """p_penalty_up[west, p2020, t000i] = 100 + i; the other nodes keep their scalars (east 500, north 1000,
    battery 3000); equal to the ``index_name: time`` twin."""
    step = _only_step(_silent_time_run(tmp_path_factory, None))
    twin = _only_step(_silent_time_run(tmp_path_factory, "time"))
    cells = _cells(step, "p_penalty_up", ["n"])
    west = cells.filter(pl.col("n") == "west")
    assert dict(zip(west["t"], west["value"])) == SILENT_PENALTY
    assert set(west["d"]) == {"p2020"}
    for node, v in (("east", 500.0), ("north", 1000.0), ("battery", 3000.0)):
        assert set(cells.filter(pl.col("n") == node)["value"]) == {v}, node
    assert cells.equals(_cells(twin, "p_penalty_up", ["n"]))


@pytest.mark.parametrize(("field", "keys", "entity"), [
    ("p_pdt_varCost_process", ["p"], ("west_east",)),
    ("p_pdt_varCost_sink", ["p", "sink"], ("coal_plant", "west")),
    ("p_pdt_varCost_source", ["p", "source"], ("coal_plant", "coal_market")),
], ids=["connection", "unit_sink", "unit_source"])
def test_silent_x_other_operational_cost_time_map_reads_as_time(tmp_path_factory, field, keys, entity) -> None:
    """The other_operational_cost of the entity at (p2020, t000i) = 0.5 + 0.01 i; equal to the twin."""
    step = _only_step(_silent_time_run(tmp_path_factory, None))
    twin = _only_step(_silent_time_run(tmp_path_factory, "time"))
    cells = _cells(step, field, keys)
    mine = cells.filter(pl.all_horizontal([pl.col(k) == v for k, v in zip(keys, entity)]))
    assert set(mine["d"]) == {"p2020"}
    assert dict(zip(mine["t"], mine["value"])) == SILENT_VARCOST
    assert cells.equals(_cells(twin, field, keys))


def test_silent_x_time_maps_objective_equals_time_labelled_twin(tmp_path_factory) -> None:
    obj = _only_step(_silent_time_run(tmp_path_factory, None)).solution.obj
    twin = _only_step(_silent_time_run(tmp_path_factory, "time")).solution.obj
    assert math.isfinite(obj)
    assert obj == pytest.approx(twin, rel=1e-9)


def test_explicit_period_row_named_like_a_timestep_is_kept_in_pd_node(tmp_path_factory, monkeypatch) -> None:
    """#76: with t0001 in model.periods_available, west penalty_up = ``index_name: period`` map {p2020: 777,
    t0001: 333} keeps both pd_node rows; the solve's only period is p2020, where penalty_up is 777.  The chain is without
    *availability*: its time map has no index name, and with a period named t0001 such a map is refused."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation import run as input_derivation_run

    values = [["model", "flexTool", "periods_available", b64({"value_type": "str", "data": ["t0001"]}, "array")],
              ["node", "west", "penalty_up", b64_map({"p2020": 777.0, "t0001": 333.0}, "period")]]
    url, scen = make_db(tmp_path_factory, alt="c72_p76", values=values, base_chain=AVAILABILITY_CHAIN[:-1],
                        fixture_json=TESTS_JSON)
    provider = FlexDataProvider()
    input_derivation_run(url, provider, scenario_name=scen, work_folder=tmp_path_factory.mktemp("c72_p76_in"))
    rows = utf8(provider.get("input/pd_node")).filter((pl.col("node") == "west")
                                                      & (pl.col("nodeParam") == "penalty_up"))
    assert {(p, float(v)) for p, v in rows.select("period", "pd_node").iter_rows()} == {("p2020", 777.0),
                                                                                         ("t0001", 333.0)}
    seen = _periods_seen(monkeypatch)
    step = _only_step({"steps": run(tmp_path_factory, url, scen)})
    assert seen and all("p2020" in v for v in seen), seen
    west = _cells(step, "p_penalty_up", ["n"]).filter(pl.col("n") == "west")
    assert west.height == 72 and set(west["value"]) == {777.0}


# ---------------------------------------------------------------------------
# A 1-D ``profile`` map without an index name (Spine's silent ``x``) whose keys are periods is a period map.  Rule
# (``_profiles._silent_map_tier`` per solve, ``validate_period_keys`` once per run):
#     keys hit the solve's periods, none of its time steps     -> period map: cell (d, t) = map[d]  (shape tests above)
#     keys hit periods AND time steps of the model (or a key is both) -> error naming the profile, the
#                                                                 parameter and the alternative
#     a period map without a value for some model periods     -> one warning per run naming those periods;
#                                                                 the profile is 0 there


def test_profile_period_map_without_some_periods_warns_and_is_0_there(tmp_path_factory) -> None:
    """Nested investment, both profiles with a value for p2020 only: ``wind_profile`` without an index name,
    ``coal_cap`` (a limit on coal_plant) labelled *period*.  Both are 0.3 in p2020 and 0 in the other periods, and one
    warning per run and profile names the alternative and the missing periods."""
    cap = ["coal_plant", "west", "coal_cap"]
    with capture_coded() as got:
        steps, _, _ = _RUNS.get(
            tmp_path_factory, alt="nested_gaps", base_chain=NESTED_CHAIN, fixture_json=TESTS_JSON,
            entities=[["profile", "coal_cap", None], ["unit__node__profile", cap, None]],
            values=[["profile", "wind_profile", "profile", b64_map({"p2020": 0.3}, None)],
                    ["profile", "coal_cap", "profile", b64_map({"p2020": 0.3})],
                    ["unit__node__profile", cap, "profile_method", b64("upper_limit")], NO_CHILD_SOLVES])
    warned = [call.details for call in got.calls if call.code == "W-0310"]
    text = "alternative 'nested_gaps': no value for p2025, p2030, p2035"
    assert sorted(warned, key=str) == [{"coal_cap": text}, {"wind_profile": text}], warned
    assert list(steps) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    for name, step in steps.items():
        cells = _cells(step, "p_profile_value", ["f"])
        for profile in ("wind_profile", "coal_cap"):
            got_cells = {(d, t): v for f, d, t, v in cells.iter_rows() if f == profile}
            assert got_cells == {(d, t): 0.3 if d == "p2020" else 0.0 for d, t in _steps_of(step)}, (name, profile)


def _input_check(tmp_path_factory, alt: str, values: list, *, nested: bool = False) -> None:
    """``input_derivation.run`` of the rolling (or nested) vehicle with *values* (raises on an input error)."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation import run as input_derivation_run

    if nested:
        url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=NESTED_CHAIN,
                            fixture_json=TESTS_JSON)
    else:
        url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=ROLL_CHAIN,
                            fixture_json=deterministic_rolling_json(tmp_path_factory))
    input_derivation_run(url, FlexDataProvider(), scenario_name=scen, work_folder=tmp_path_factory.mktemp(f"{alt}_in"))


@pytest.mark.parametrize(("profile", "keys", "nested"), [
    ("wind", {PERIOD: 0.3, "t0001": 0.5}, False),
    ("wind_profile", {"p2020": 0.3, "t0001": 0.5}, True),
], ids=["rolling", "nested"])
def test_silent_x_profile_with_period_and_time_keys_is_an_error(tmp_path_factory, profile, keys, nested) -> None:
    """A silent-x map mixing a period and a time step stops the run before any solve, naming the
    profile, the parameter and the alternative, and asking for the index name."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    alt = f"c73d_{'n' if nested else 'r'}"
    with pytest.raises(FlexToolConfigError) as err:
        _input_check(tmp_path_factory, alt, [["profile", profile, "profile", b64_map(keys, None)]], nested=nested)
    text = str(err.value)
    assert (f"profile '{profile}', parameter 'profile' (alternative '{alt}'): the map keys match both periods and "
            "time steps of the model; set the map's index name to 'period' or 'time'") in text, text
    assert text.count("match both periods and time steps") == 1, text


def test_silent_x_profile_key_that_is_a_period_and_a_timestep_is_an_error(tmp_path_factory) -> None:
    """With t0001 in model.periods_available, a silent-x {t0001: 0.5} is both a period and a time step map:
    the same error as mixed keys."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    values = [["model", "flextool", "periods_available", b64({"value_type": "str", "data": ["t0001"]}, "array")],
              ["profile", "wind", "profile", b64_map({"t0001": 0.5}, None)]]
    with pytest.raises(FlexToolConfigError) as err:
        _input_check(tmp_path_factory, "c73_o9", values)
    assert ("profile 'wind', parameter 'profile' (alternative 'c73_o9'): the map keys match both periods and time "
            "steps of the model") in str(err.value), str(err.value)


def test_silent_x_profile_key_that_is_no_period_is_an_error(tmp_path_factory) -> None:
    """A silent-x {foo: 0.5} -> 'foo' is not a period, with the
    periods_available hint."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError) as err:
        _input_check(tmp_path_factory, "c73_e", [["profile", "wind", "profile", b64_map({"foo": 0.5}, None)]])
    text = str(err.value)
    assert "profile 'wind', parameter 'profile' (alternative 'c73_e'): map key 'foo' is not a period" in text, text
    assert "add it to model.periods_available" in text, text
