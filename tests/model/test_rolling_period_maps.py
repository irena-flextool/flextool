"""Rolling and nested sub-solves use period-map values of efficiency and profiles (#61).

A roll of a ``rolling_window`` solve and a per-period sub-solve of a nested investment are windows of the parent
solve, so a value given as a period map ``{d: v}`` must reach them exactly as it reaches a single solve:

    value_roll[k, d, t] = value_single[k, d, t]      for every (d, t) of the roll

These sub-solves skip the DB-direct ``apply_derived_*`` passes and keep the CSV seeds of the per-solve emit.
Before the fix:
- the emit ``pdtProcess`` cascade had no period tier for ``efficiency`` / ``efficiency_at_min_load`` /
  ``min_load`` (``pt_process`` drops period-labelled maps and ``pd_process`` did not list them), so
  ``p_slope``, ``p_flow_upper`` and ``p_indirect_input_cap`` used efficiency 1 and no min-load section;
- the emit ``pdtProfile`` had no period tier, so a period-keyed profile (1-D period or 2-D period x time) read
  as 0.

The criterion: inside one solve mode, a period map gives the same parameters and objective as the equivalent
scalar (or time curve), and a roll's parameters equal the matching slice of the single solve.

A silent-``x`` **time** map of one of these parameters, or of a node penalty / availability / self-discharge /
storage reference value or an other_operational_cost, must not leak its timestep names into the period specs
(``pd_process``, ``pd_node``, ``pd_process_sink``, ``pd_process_source``) or the period universe (``periodAll``).

Vehicles (databases built from JSON, never a checked-in ``.sqlite``):
- ``1_week_rolling_wind`` of ``tests/fixtures/stochastics.json`` with its stochastic data removed: one period
  ``period1`` (168 h), rolls of 96 h jumping 24 h, so 7 synthetic rolls ``1week_rolling_roll_<n>``.
- ``invest_5weeks`` of ``tests/fixtures/tests.json`` with nested ``invest_periods``: the synthetic sub-solves
  ``invest_5weeks_<p>``.
- ``network_coal_wind_battery_co2_fullYear_availability`` of ``tests/fixtures/tests.json`` (x-labelled time
  maps of unit / connection ``availability``; one 72-step period p2020).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._storage_view import NODE_PARAMETERS
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import b64, is_realization, make_db, run, utf8

REPO = Path(__file__).resolve().parents[2]
STOCHASTICS_JSON = REPO / "tests" / "fixtures" / "stochastics.json"
TESTS_JSON = REPO / "tests" / "fixtures" / "tests.json"

ROLL_CHAIN = ["init", "base", "system", "1week_rolling"]
PERIOD = "period1"
T168 = [f"t{i:04d}" for i in range(1, 169)]
CURVE = {t: round(0.2 + 0.001 * i, 6) for i, t in enumerate(T168)}


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


# ---------------------------------------------------------------------------
# Value / database helpers


def scalar(v: float) -> list:
    return b64(float(v), "float")


def pmap(values: dict, index_name: str | None = "period") -> list:
    """1-D map (``index_name=None``: Spine's silent ``x`` index)."""
    m = {"type": "map", "index_type": "str", "data": [[k, v] for k, v in values.items()]}
    if index_name is not None:
        m["index_name"] = index_name
    return b64(m, "map")


def tmap(tv: dict) -> list:
    return pmap(tv, index_name="time")


def ptmap(per: dict) -> list:
    """2-D map period -> time -> value."""
    return b64({"type": "map", "index_type": "str", "index_name": "period", "data": [
        [d, {"type": "map", "index_type": "str", "index_name": "time",
             "data": [[t, v] for t, v in tv.items()]}] for d, tv in per.items()]}, "map")


def _deterministic_rolling_json(tmp_path_factory, alt: str) -> Path:
    """``stochastics.json`` without its stochastic data, plus the connection ``link`` (activated in ``alt``)."""
    data = json.loads(STOCHASTICS_JSON.read_text())
    data["parameter_values"] = [
        pv for pv in data["parameter_values"]
        if pv[2] not in ("stochastic_branches", "include_stochastics")
        and not (pv[0] == "profile" and pv[1] == "wind" and pv[4] in ("1week_rolling", "2day"))]
    data["entities"] += [["connection", "link", None],
                         ["connection__node__node", ["link", "gas_market", "coal_market"], None]]
    data["entity_alternatives"].append(["connection", ["link"], alt, True])
    path = tmp_path_factory.mktemp(f"{alt}_json") / "stochastics_det.json"
    path.write_text(json.dumps(data))
    return path


_RUNS: dict = {}


def _roll(tmp_path_factory, values: list, *, single: bool = False) -> dict:
    key = json.dumps([values, single])
    if key not in _RUNS:
        alt = f"c8_{len(_RUNS)}"
        values = list(values)
        if single:
            values.append(["solve", "1week_rolling", "solve_mode", b64("single_solve", "str")])
        url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=ROLL_CHAIN,
                            fixture_json=_deterministic_rolling_json(tmp_path_factory, alt))
        _RUNS[key] = run(tmp_path_factory, url, scen)
    return _RUNS[key]


def _frame(x) -> pl.DataFrame:
    assert x is not None, "parameter is None"
    f = getattr(x, "frame", x)
    if isinstance(f, pl.LazyFrame):
        f = f.collect()
    return utf8(f)


def _canon(x) -> pl.DataFrame:
    f = _frame(x)
    return f.sort(f.columns)


def _value(x, **keys) -> set[float]:
    f = _frame(x)
    for col, val in keys.items():
        f = f.filter(pl.col(col) == val)
    return {round(float(v), 9) for v in f["value"]}


# ---------------------------------------------------------------------------
# Rolling vehicle: efficiency family and profile, period map vs scalar


def _values(as_map: bool) -> list:
    def v(x):
        return pmap({PERIOD: x}) if as_map else scalar(x)

    return [
        ["unit", "coal_plant", "efficiency", v(0.5)],                      # direct unit
        ["unit", "hydro_plant", "efficiency", v(1.5)],                     # two outputs: indirect
        ["unit", "gas_plant", "conversion_method", b64("min_load_efficiency", "str")],
        ["unit", "gas_plant", "startup_method", b64("linear", "str")],
        ["unit", "gas_plant", "min_load", v(0.3)],
        ["unit", "gas_plant", "efficiency_at_min_load", scalar(0.6)],      # schema: constant only
        ["connection", "link", "existing", scalar(100.0)],
        ["connection", "link", "transfer_method", b64("regular", "str")],
        ["connection", "link", "efficiency", v(0.7)],
        ["profile", "wind", "profile", v(0.35)],
    ]


@pytest.fixture(scope="module")
def roll_map(tmp_path_factory):
    return _roll(tmp_path_factory, _values(as_map=True))


@pytest.fixture(scope="module")
def roll_scalar(tmp_path_factory):
    return _roll(tmp_path_factory, _values(as_map=False))


@pytest.fixture(scope="module")
def single_map(tmp_path_factory):
    return _roll(tmp_path_factory, _values(as_map=True), single=True)


def _assert_rolls(steps: dict) -> None:
    assert len(steps) > 1
    assert all("_roll_" in name for name in steps), list(steps)


def test_efficiency_maps_equal_scalars_in_rolls(roll_map, roll_scalar) -> None:
    _assert_rolls(roll_map)
    assert list(roll_map) == list(roll_scalar)
    for name, s_map in roll_map.items():
        s_scalar = roll_scalar[name]
        dm, ds = s_map.flex_data, s_scalar.flex_data
        # Unrounded (#140), compared at 9 decimals: slope = 1/efficiency; gas_plant (efficiency 0.9, min_load 0.3
        # at efficiency 0.6) slope = (1/0.9 - 0.3/0.6) / (1 - 0.3).
        assert _value(dm.p_slope, p="coal_plant") == {2.0}, name
        assert _value(dm.p_slope, p="hydro_plant") == {round(1 / 1.5, 9)}, name
        assert _value(dm.p_slope, p="gas_plant") == {round((1 / 0.9 - 0.3 / 0.6) / 0.7, 9)}, name
        assert _value(dm.p_slope, p="link") == {round(1 / 0.7, 9)}, name
        assert _value(dm.p_flow_upper, p="hydro_plant", source="hydro_reservoir", sink="hydro_plant") == {
            round(1 / 1.5, 9)}
        for field in ("p_slope", "p_section", "p_flow_upper", "p_indirect_input_cap"):
            assert _canon(getattr(dm, field)).equals(_canon(getattr(ds, field))), (name, field)
        assert s_map.solution.obj == pytest.approx(s_scalar.solution.obj, rel=1e-9), name


def test_profile_period_map_equals_scalar_in_rolls(roll_map, roll_scalar) -> None:
    for name, s_map in roll_map.items():
        assert _value(s_map.flex_data.p_profile_value, f="wind") == {0.35}, name
        assert _canon(s_map.flex_data.p_profile_value).equals(
            _canon(roll_scalar[name].flex_data.p_profile_value)), name


def test_profile_period_curve_equals_time_curve_in_rolls(tmp_path_factory) -> None:
    curve = _roll(tmp_path_factory, [["profile", "wind", "profile", ptmap({PERIOD: CURVE})]])
    ref = _roll(tmp_path_factory, [["profile", "wind", "profile", tmap(CURVE)]])
    _assert_rolls(curve)
    assert list(curve) == list(ref)
    for name, s_curve in curve.items():
        assert _frame(s_curve.flex_data.p_profile_value).height > 0, name
        assert _canon(s_curve.flex_data.p_profile_value).equals(
            _canon(ref[name].flex_data.p_profile_value)), name
        assert s_curve.solution.obj == pytest.approx(ref[name].solution.obj, rel=1e-9), name


def _slice(single, roll, field: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``field`` of the single solve restricted to the roll's (d, t), and the roll's ``field``; both sorted."""
    r = _canon(getattr(roll, field))
    s = _canon(getattr(single, field)).join(r.select("d", "t").unique(), on=["d", "t"], how="semi")
    return s.sort(s.columns), r


def test_rolls_match_single_solve_parameters(roll_map, single_map) -> None:
    assert len(single_map) == 1
    single = next(iter(single_map.values())).flex_data
    for name, step in roll_map.items():
        s, r = _slice(single, step.flex_data, "p_profile_value")
        assert r.height > 0 and s.equals(r), name
        for field in ("p_slope", "p_flow_upper"):
            s, r = _slice(single, step.flex_data, field)
            keys = [c for c in r.columns if c != "value"]
            assert s.select(keys).equals(r.select(keys)), (name, field)
            assert s["value"].to_list() == pytest.approx(r["value"].to_list(), rel=1e-12), (name, field)


# ---------------------------------------------------------------------------
# Nested investment: the per-period sub-solves ``invest_5weeks_<p>``

NESTED_CHAIN = ["init", "west", "coal", "coal_invest", "wind", "battery", "5weeks", "invest_solveSequence_5weeks",
                "invest_allYears_5weeks", "invest_oneYear4Times_5weeks", "invest_twoYears4Times_5weeks"]
NESTED_PERIODS = ["p2020", "p2025", "p2030", "p2035"]


def _nested(tmp_path_factory, as_map: bool) -> dict:
    def v(x):
        return pmap({p: x for p in NESTED_PERIODS}) if as_map else scalar(x)

    values = [["unit", "coal_plant", "efficiency", v(0.5)],
              ["unit", "coal_plant", "conversion_method", b64("min_load_efficiency", "str")],
              ["unit", "coal_plant", "startup_method", b64("linear", "str")],
              ["unit", "coal_plant", "min_load", v(0.3)],
              ["unit", "coal_plant", "efficiency_at_min_load", scalar(0.4)],
              ["profile", "wind_profile", "profile", v(0.35)],
              ["solve", "invest_5weeks", "contains_solves",
               b64({"type": "array", "value_type": "str", "data": []}, "array")]]
    key = json.dumps(["nested", values])
    if key not in _RUNS:
        url, scen = make_db(tmp_path_factory, alt=f"c8_{len(_RUNS)}", values=values, base_chain=NESTED_CHAIN,
                            fixture_json=TESTS_JSON)
        _RUNS[key] = run(tmp_path_factory, url, scen)
    return _RUNS[key]


def test_period_maps_on_nested_investment_sub_solves(tmp_path_factory) -> None:
    as_map = _nested(tmp_path_factory, as_map=True)
    as_scalar = _nested(tmp_path_factory, as_map=False)
    assert list(as_map) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    assert list(as_map) == list(as_scalar)
    for name, s_map in as_map.items():
        dm, ds = s_map.flex_data, as_scalar[name].flex_data
        # efficiency 0.5, min_load 0.3 at efficiency 0.4: slope = (1/0.5 - 0.3/0.4) / 0.7
        assert _value(dm.p_slope, p="coal_plant") == {round((2.0 - 0.75) / 0.7, 9)}, name
        assert _value(dm.p_profile_value, f="wind_profile") == {0.35}, name
        for field in ("p_slope", "p_section", "p_flow_upper", "p_profile_value"):
            assert _canon(getattr(dm, field)).equals(_canon(getattr(ds, field))), (name, field)
        assert s_map.solution.obj == pytest.approx(as_scalar[name].solution.obj, rel=1e-9), name


# ---------------------------------------------------------------------------
# Q13: a genuine period x time (2-D) map of the efficiency family reaches every path, the same as the
# equivalent 1-D time map (single solve was already equal before the fix; rolling / nested / stochastic
# rolling fell through to the scalar / def1 / 0 default because neither ``pd_process`` nor ``pt_process``
# carries a 2-D map).


def _mild_curve(base: float, times: list) -> dict:
    """A +-5% curve of *base* over *times* — any shape works; what matters is that the 2-D map and the
    1-D time map author the SAME per-time value, so an equal result proves the 2-D map reached the
    right tier."""
    return {t: round(base * (0.95 + 0.0006 * i), 6) for i, t in enumerate(times)}


def _eff_family_values(times: list, as_2d: bool) -> list:
    def v(base):
        curve = _mild_curve(base, times)
        return ptmap({PERIOD: curve}) if as_2d else tmap(curve)

    return [
        ["unit", "coal_plant", "efficiency", v(0.5)],
        ["unit", "hydro_plant", "efficiency", v(1.5)],
        ["unit", "gas_plant", "conversion_method", b64("min_load_efficiency", "str")],
        ["unit", "gas_plant", "startup_method", b64("linear", "str")],
        ["unit", "gas_plant", "min_load", v(0.3)],
        ["unit", "gas_plant", "efficiency_at_min_load", v(0.6)],
        ["unit", "gas_plant", "availability", v(0.8)],
        ["connection", "link", "existing", scalar(100.0)],
        ["connection", "link", "transfer_method", b64("regular", "str")],
        ["connection", "link", "efficiency", v(0.7)],
    ]


def test_period_time_2d_maps_equal_time_maps_in_rolls(tmp_path_factory) -> None:
    """Rolling (``1week_rolling``): a 2-D map ``{period1: {t: v}}`` of unit efficiency / min_load /
    efficiency_at_min_load / availability and connection efficiency gives the same ``p_slope``,
    ``p_section``, ``p_flow_upper``, ``p_indirect_input_cap`` and objective as the equivalent 1-D time
    map, in every roll."""
    as_2d = _roll(tmp_path_factory, _eff_family_values(T168, as_2d=True))
    as_1d = _roll(tmp_path_factory, _eff_family_values(T168, as_2d=False))
    _assert_rolls(as_2d)
    assert list(as_2d) == list(as_1d)
    for name, s2 in as_2d.items():
        d2, d1 = s2.flex_data, as_1d[name].flex_data
        for field in ("p_slope", "p_section", "p_flow_upper", "p_indirect_input_cap"):
            assert _canon(getattr(d2, field)).equals(_canon(getattr(d1, field))), (name, field)
        assert s2.solution.obj == pytest.approx(as_1d[name].solution.obj, rel=1e-9), name


def test_period_time_2d_maps_equal_time_maps_on_nested_investment_sub_solves(tmp_path_factory) -> None:
    """Nested investment (``invest_5weeks``): the same property on the per-period sub-solves. The
    representative timestep names are shared across ``NESTED_PERIODS`` (discovered from the existing
    scalar baseline), so the same curve is authored as one ``pdt_process`` block per period (2-D) and as
    a single ``pt_process`` curve (1-D)."""
    baseline = _nested(tmp_path_factory, as_map=False)
    times = sorted({t for step in baseline.values() for t in _frame(step.flex_data.dt)["t"].to_list()})
    assert times

    def v(base, as_2d):
        curve = _mild_curve(base, times)
        return ptmap({p: curve for p in NESTED_PERIODS}) if as_2d else tmap(curve)

    def values(as_2d: bool) -> list:
        return [["unit", "coal_plant", "efficiency", v(0.5, as_2d)],
                ["unit", "coal_plant", "conversion_method", b64("min_load_efficiency", "str")],
                ["unit", "coal_plant", "startup_method", b64("linear", "str")],
                ["unit", "coal_plant", "min_load", v(0.3, as_2d)],
                ["unit", "coal_plant", "efficiency_at_min_load", v(0.4, as_2d)],
                ["solve", "invest_5weeks", "contains_solves",
                 b64({"type": "array", "value_type": "str", "data": []}, "array")]]

    def run_nested(as_2d: bool) -> dict:
        key = json.dumps(["nested_q13", as_2d, times])
        if key not in _RUNS:
            url, scen = make_db(tmp_path_factory, alt=f"c8_{len(_RUNS)}", values=values(as_2d),
                                base_chain=NESTED_CHAIN, fixture_json=TESTS_JSON)
            _RUNS[key] = run(tmp_path_factory, url, scen)
        return _RUNS[key]

    as_2d, as_1d = run_nested(True), run_nested(False)
    assert list(as_2d) == list(as_1d) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    for name, s2 in as_2d.items():
        d2, d1 = s2.flex_data, as_1d[name].flex_data
        for field in ("p_slope", "p_section", "p_flow_upper"):
            assert _canon(getattr(d2, field)).equals(_canon(getattr(d1, field))), (name, field)
        assert s2.solution.obj == pytest.approx(as_1d[name].solution.obj, rel=1e-9), name


def test_period_time_2d_maps_equal_time_maps_in_stochastic_rolling(tmp_path_factory) -> None:
    """Stochastic rolling (``test_stochastic_time_params``'s ``1_week_rolling_wind`` vehicle):
    ``coal_plant`` is a stochastic-group entity, so its rolls mint branch periods even though the 2-D
    map authored here is not itself stochastic — a branch period without its own ``pdt`` row must
    inherit the anchor's, exactly like the ``pd`` tier does."""
    from tests.model.test_stochastic_time_params import (
        _reserve_entities, _roll_values, _run, ROLLING, STOCH_NODE, STOCH_UNIT,
    )

    def v(base, as_2d):
        curve = _mild_curve(base, T168)
        return ptmap({PERIOD: curve}) if as_2d else tmap(curve)

    def values(as_2d: bool) -> list:
        return _roll_values(labelled=False) + [
            ["unit", "coal_plant", "conversion_method", b64("min_load_efficiency", "str")],
            ["unit", "coal_plant", "startup_method", b64("linear", "str")],
            ["unit", "coal_plant", "efficiency", v(0.5, as_2d)],
            ["unit", "coal_plant", "min_load", v(0.3, as_2d)],
            ["unit", "coal_plant", "efficiency_at_min_load", v(0.6, as_2d)],
        ]

    entities = STOCH_UNIT + STOCH_NODE + _reserve_entities(second=True)
    as_2d = _run(tmp_path_factory, ROLLING, values(True), entities)
    as_1d = _run(tmp_path_factory, ROLLING, values(False), entities)
    assert list(as_2d) == list(as_1d)
    # The stochastic rolls (the realization rolls the designation interleaves have no branch periods).
    rolls = [k for k in as_2d if "_roll_" in k and not is_realization(k)]
    assert len(rolls) == 7, list(as_2d)
    for name in rolls:
        d2, d1 = as_2d[name].flex_data, as_1d[name].flex_data
        periods = set(_canon(d2.p_slope).filter(pl.col("p") == "coal_plant")["d"].to_list())
        # branch periods present (inheritance tier exercised), except in the last roll, its jump only since 4.7.0
        assert bool(periods - {PERIOD}) == (name != rolls[-1]), (name, periods)
        for field in ("p_slope", "p_section"):
            c2 = _canon(getattr(d2, field)).filter(pl.col("p") == "coal_plant")
            c1 = _canon(getattr(d1, field)).filter(pl.col("p") == "coal_plant")
            assert c2.equals(c1), (name, field)
        assert as_2d[name].solution.obj == pytest.approx(as_1d[name].solution.obj, rel=1e-9), name


# ---------------------------------------------------------------------------
# Silent-``x`` time maps of the efficiency family stay out of ``pd_process`` and ``periodAll``


@pytest.fixture(scope="module")
def availability_db(tmp_path_factory) -> str:
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db

    url = json_to_db(TESTS_JSON, tmp_path_factory.mktemp("c8_avail") / "tests.sqlite")
    migrate_database(url)
    return url


AVAILABILITY_SCENARIO = "network_coal_wind_battery_co2_fullYear_availability"
TIMESTEPS_72 = [f"t{i:04d}" for i in range(1, 73)]


def test_silent_x_time_maps_stay_out_of_pd_process(availability_db, tmp_path) -> None:
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation import run as input_derivation_run

    provider = FlexDataProvider()
    input_derivation_run(availability_db, provider, scenario_name=AVAILABILITY_SCENARIO, work_folder=tmp_path)
    # the vehicle authors x-labelled time maps of unit / connection availability, read by pt_process
    pt = provider.get("input/pt_process")
    assert pt.filter(pl.col("processParam") == "availability").height > 0
    pd_process = provider.get("input/pd_process")
    leaked = pd_process.filter(pl.col("period").is_in(TIMESTEPS_72))
    assert leaked.height == 0, leaked


def test_silent_x_time_maps_stay_out_of_period_universe(availability_db, tmp_path_factory, monkeypatch) -> None:
    from flextool.engine.preprocess.emit import _per_solve

    seen: list[list[str]] = []
    orig = _per_solve._emit_singles

    def spy(provider, key, header, values):
        if key == "solve_data/periodAll_set.csv":
            seen.append(list(values))
        return orig(provider, key, header, values)

    monkeypatch.setattr(_per_solve, "_emit_singles", spy)
    run(tmp_path_factory, availability_db, AVAILABILITY_SCENARIO)
    assert seen and all(v == ["p2020"] for v in seen), seen


# ---------------------------------------------------------------------------
# Silent-``x`` time maps of the node and source / sink period twins (item 72)
#
# ``pd_node`` (penalty_up, penalty_down, availability, self_discharge_loss, storage_state_reference_value),
# ``pd_process`` (connection other_operational_cost), ``pd_process_sink`` and ``pd_process_source``
# (other_operational_cost) are the period twins of ``pt_*`` specs, so a silent-``x`` time map passes both filters.
# Its timestep rows must not reach the period specs (a timestep is never a period): the timesteps must not join
# ``periodAll`` and the value must equal the same map labelled ``index_name: time``.  Values (oracle):
#     west penalty_up                              {t000i: 100 + i}        (t0001 -> 101, t0072 -> 172)
#     west_east / (coal_plant, west) / (coal_plant, coal_market) other_operational_cost {t000i: 0.5 + 0.01 i}

SILENT_PENALTY = {t: 100.0 + i for i, t in enumerate(TIMESTEPS_72, start=1)}
SILENT_VARCOST = {t: round(0.5 + 0.01 * i, 2) for i, t in enumerate(TIMESTEPS_72, start=1)}
AVAILABILITY_CHAIN = ["init", "west", "coal", "wind", "battery", "network", "co2_price", "fullYear", "availability"]


def _silent_time_values(index_name: str | None) -> list:
    return [
        ["node", "west", "penalty_up", pmap(SILENT_PENALTY, index_name)],
        ["connection", "west_east", "other_operational_cost", pmap(SILENT_VARCOST, index_name)],
        ["unit__outputNode", ["coal_plant", "west"], "other_operational_cost", pmap(SILENT_VARCOST, index_name)],
        ["unit__inputNode", ["coal_plant", "coal_market"], "other_operational_cost",
         pmap(SILENT_VARCOST, index_name)],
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
                  for k in ("pd_node", "pd_process", "pd_process_sink", "pd_process_source")}
        with pytest.MonkeyPatch.context() as mp:
            periods = _periods_seen(mp)
            steps = run(tmp_path_factory, url, scen)
        _SILENT_RUNS[index_name] = {"steps": steps, "periods": periods, "inputs": inputs}
    return _SILENT_RUNS[index_name]


def _cells(field, dt, keys: list[str]) -> pl.DataFrame:
    """``field`` broadcast over ``dt``: sorted ``(*keys, d, t, value)``, values rounded to 9 decimals."""
    f = _frame(field)
    grid = _frame(dt).select("d", "t").unique()
    if {"d", "t"} <= set(f.columns):
        f = f.join(grid, on=["d", "t"], how="semi")
    elif "t" in f.columns:
        f = f.join(grid, on="t", how="inner")
    elif "d" in f.columns:
        f = f.join(grid, on="d", how="inner")
    else:
        f = f.join(grid, how="cross")
    return f.select(*keys, "d", "t", pl.col("value").cast(pl.Float64).round(9)).sort(*keys, "d", "t")


def _only_step(case: dict):
    (step,) = case["steps"].values()
    assert _frame(step.flex_data.dt)["d"].unique().to_list() == ["p2020"]
    return step


@pytest.mark.parametrize("spec", ["pd_node", "pd_process", "pd_process_sink", "pd_process_source"])
def test_silent_x_time_maps_stay_out_of_node_and_source_sink_period_specs(tmp_path_factory, spec) -> None:
    """No row of the period spec has a timestep in its ``period`` column."""
    inputs = _silent_time_run(tmp_path_factory, None)["inputs"]
    leaked = inputs[spec].filter(pl.col("period").is_in(TIMESTEPS_72))
    assert leaked.height == 0, leaked


def test_silent_x_node_and_source_sink_time_maps_stay_out_of_period_universe(tmp_path_factory) -> None:
    seen = _silent_time_run(tmp_path_factory, None)["periods"]
    assert seen and all(v == ["p2020"] for v in seen), seen


def test_silent_x_node_penalty_time_map_reads_as_time(tmp_path_factory) -> None:
    """p_penalty_up[west, p2020, t000i] = 100 + i; the other nodes keep their scalars (east 500, north 1000,
    battery 3000); equal to the ``index_name: time`` twin."""
    step = _only_step(_silent_time_run(tmp_path_factory, None))
    twin = _only_step(_silent_time_run(tmp_path_factory, "time"))
    cells = _cells(step.flex_data.p_penalty_up, step.flex_data.dt, ["n"])
    west = cells.filter(pl.col("n") == "west")
    assert dict(zip(west["t"], west["value"])) == SILENT_PENALTY
    assert set(west["d"]) == {"p2020"}
    for node, v in (("east", 500.0), ("north", 1000.0), ("battery", 3000.0)):
        assert set(cells.filter(pl.col("n") == node)["value"]) == {v}, node
    assert cells.equals(_cells(twin.flex_data.p_penalty_up, twin.flex_data.dt, ["n"]))


@pytest.mark.parametrize(("field", "keys", "entity"), [
    ("p_pdt_varCost_process", ["p"], ("west_east",)),
    ("p_pdt_varCost_sink", ["p", "sink"], ("coal_plant", "west")),
    ("p_pdt_varCost_source", ["p", "source"], ("coal_plant", "coal_market")),
], ids=["connection", "unit_sink", "unit_source"])
def test_silent_x_other_operational_cost_time_map_reads_as_time(tmp_path_factory, field, keys, entity) -> None:
    """The other_operational_cost of the entity at (p2020, t000i) = 0.5 + 0.01 i; equal to the twin."""
    step = _only_step(_silent_time_run(tmp_path_factory, None))
    twin = _only_step(_silent_time_run(tmp_path_factory, "time"))
    cells = _cells(getattr(step.flex_data, field), step.flex_data.dt, keys)
    mine = cells.filter(pl.all_horizontal([pl.col(k) == v for k, v in zip(keys, entity)]))
    assert set(mine["d"]) == {"p2020"}
    assert dict(zip(mine["t"], mine["value"])) == SILENT_VARCOST
    assert cells.equals(_cells(getattr(twin.flex_data, field), twin.flex_data.dt, keys))


def test_silent_x_time_maps_objective_equals_time_labelled_twin(tmp_path_factory) -> None:
    obj = _only_step(_silent_time_run(tmp_path_factory, None)).solution.obj
    twin = _only_step(_silent_time_run(tmp_path_factory, "time")).solution.obj
    assert math.isfinite(obj)
    assert obj == pytest.approx(twin, rel=1e-9)


def test_explicit_period_row_named_like_a_timestep_is_kept_in_pd_node(tmp_path_factory, monkeypatch) -> None:
    """#76: with t0001 in model.periods_available, west penalty_up = ``index_name: period`` map {p2020: 777,
    t0001: 333} keeps both pd_node rows; the solve's only period is p2020, where penalty_up is 777."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation import run as input_derivation_run

    values = [["model", "flexTool", "periods_available", b64({"value_type": "str", "data": ["t0001"]}, "array")],
              ["node", "west", "penalty_up", pmap({"p2020": 777.0, "t0001": 333.0}, "period")]]
    url, scen = make_db(tmp_path_factory, alt="c72_p76", values=values, base_chain=AVAILABILITY_CHAIN,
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
    west = _cells(step.flex_data.p_penalty_up, step.flex_data.dt, ["n"]).filter(pl.col("n") == "west")
    assert west.height == 72 and set(west["value"]) == {777.0}

# ---------------------------------------------------------------------------
# Node availability, penalty_up / penalty_down and self_discharge_loss given as a period x time (2-D) map.
#
# On a roll / nested sub-solve these fields come from the DB-direct producers (``apply_direct_params_b`` resolves
# ``p_node_availability`` and ``p_state_self_discharge`` through ``_param_shapes`` over the step's own ``dt``;
# ``apply_penalty_params`` replaces the ``pdtNode`` seed of ``p_penalty_up`` / ``_down``), so a 2-D map must give
# the same per-(n, d, t) value as the equivalent 1-D time map and, for a constant, as the scalar:
#
#     field_2d[n, d, t] = field_1d[n, d, t] (= field_scalar[n, d, t] for a constant)   every (d, t) of the step
#
# The fields keep their authored axes ((n, t) for a time map, (n, d, t) for a 2-D map, (n) for a scalar), so
# every comparison is made after broadcasting the field over the step's ``dt``.

NODE_FIELDS = ("p_node_availability", "p_state_self_discharge", "p_penalty_up", "p_penalty_down")
NODE_BASE = {("hydro_reservoir", "availability"): 0.8, ("hydro_reservoir", "self_discharge_loss"): 0.001,
             ("demand_node", "penalty_up"): 5000.0, ("demand_node", "penalty_down"): 4000.0}


def _node_cells(field, dt) -> pl.DataFrame:
    """``field`` broadcast over ``dt``: sorted ``(n, d, t, value)``, values rounded to 9 decimals."""
    f = _frame(field)
    grid = _frame(dt).select("d", "t").unique()
    if {"d", "t"} <= set(f.columns):
        f = f.join(grid, on=["d", "t"], how="semi")
    elif "t" in f.columns:
        f = f.join(grid, on="t", how="inner")
    elif "d" in f.columns:
        f = f.join(grid, on="d", how="inner")
    else:
        f = f.join(grid, how="cross")
    return (f.select("n", "d", "t", pl.col("value").cast(pl.Float64).round(9))
             .sort("n", "d", "t"))


def _node_values(shape: str, times: list, periods: list, base: dict = NODE_BASE, *, constant: bool = False) -> list:
    """``shape``: ``"2d"`` (one ``{t: v}`` block per period), ``"1d"`` (one ``{t: v}`` time map) or ``"scalar"``."""
    out = []
    for (node, param), b in base.items():
        curve = {t: b for t in times} if constant else _mild_curve(b, times)
        if shape == "2d":
            val = ptmap({p: curve for p in periods})
        elif shape == "1d":
            val = tmap(curve)
        else:
            val = scalar(b)
        # A storage parameter is written on the node's storage (named as the node; data version 85).
        out.append(["storage" if param in NODE_PARAMETERS else "node", node, param, val])
    return out


def _assert_node_steps_equal(case: dict, twin: dict, fields=NODE_FIELDS, steps=None) -> None:
    assert list(case) == list(twin)
    for name in steps if steps is not None else list(case):
        dc, dw = case[name].flex_data, twin[name].flex_data
        for field in fields:
            c, w = _node_cells(getattr(dc, field), dc.dt), _node_cells(getattr(dw, field), dw.dt)
            assert c.height > 0, (name, field)
            assert c.equals(w), (name, field)
        assert case[name].solution.obj == pytest.approx(twin[name].solution.obj, rel=1e-9), name


@pytest.mark.parametrize("single", [False, True], ids=["rolling", "single"])
def test_node_period_time_2d_maps_equal_time_maps(tmp_path_factory, single: bool) -> None:
    """``1week_rolling`` (7 rolls) and the same solve as one single solve: a 2-D ``{period1: {t: v}}`` map of
    hydro_reservoir availability / self_discharge_loss and demand_node penalty_up / penalty_down gives the same
    four fields on every (d, t) and the same objective as the equivalent 1-D time map."""
    as_2d = _roll(tmp_path_factory, _node_values("2d", T168, [PERIOD]), single=single)
    as_1d = _roll(tmp_path_factory, _node_values("1d", T168, [PERIOD]), single=single)
    if single:
        assert len(as_2d) == 1
    else:
        _assert_rolls(as_2d)
    _assert_node_steps_equal(as_2d, as_1d)


@pytest.mark.parametrize("mode", ["single", "rolling", "stochastic_rolling"])
def test_node_constant_equals_equivalent_maps(tmp_path_factory, mode: str) -> None:
    """A constant c authored as a scalar, as a 2-D period x time map and as a 1-D time map gives the same four
    node fields and objective, in a single solve, in rolls and in stochastic rolls."""
    if mode == "stochastic_rolling":
        from tests.model.test_stochastic_time_params import ROLLING, STOCH_NODE, STOCH_UNIT, _run

        def runs(shape):
            return _run(tmp_path_factory, ROLLING, _node_values(shape, T168, [PERIOD], constant=True),
                        STOCH_UNIT + STOCH_NODE)
    else:
        def runs(shape):
            return _roll(tmp_path_factory, _node_values(shape, T168, [PERIOD], constant=True),
                         single=mode == "single")

    sc, as_2d, as_1d = runs("scalar"), runs("2d"), runs("1d")
    _assert_node_steps_equal(as_2d, sc)
    _assert_node_steps_equal(as_1d, sc)


def test_node_period_time_2d_maps_equal_time_maps_on_nested_investment_sub_solves(tmp_path_factory) -> None:
    """Nested investment (``invest_5weeks``): battery availability / self_discharge_loss and west penalty_up as
    one ``{t: v}`` block per ``NESTED_PERIODS`` period (2-D) vs one time curve (1-D), on every
    ``invest_5weeks_<p>`` sub-solve.  The timestep names are discovered from the scalar baseline."""
    baseline = _nested(tmp_path_factory, as_map=False)
    times = sorted({t for step in baseline.values() for t in _frame(step.flex_data.dt)["t"].to_list()})
    assert times
    base = {("battery", "availability"): 0.9, ("battery", "self_discharge_loss"): 0.002,
            ("west", "penalty_up"): 6000.0}
    no_nested_children = ["solve", "invest_5weeks", "contains_solves",
                          b64({"type": "array", "value_type": "str", "data": []}, "array")]

    def run_nested(shape: str) -> dict:
        values = _node_values(shape, times, NESTED_PERIODS, base) + [no_nested_children]
        key = json.dumps(["nested_node", values])
        if key not in _RUNS:
            url, scen = make_db(tmp_path_factory, alt=f"c8_{len(_RUNS)}", values=values,
                                base_chain=NESTED_CHAIN, fixture_json=TESTS_JSON)
            _RUNS[key] = run(tmp_path_factory, url, scen)
        return _RUNS[key]

    as_2d, as_1d = run_nested("2d"), run_nested("1d")
    assert list(as_2d) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    _assert_node_steps_equal(as_2d, as_1d, fields=("p_node_availability", "p_state_self_discharge", "p_penalty_up"))


def test_node_period_time_2d_maps_equal_time_maps_in_stochastic_rolling(tmp_path_factory) -> None:
    """Stochastic rolling (``1_week_rolling_wind``): hydro_reservoir availability / self_discharge_loss as a 2-D
    map vs a 1-D time map, next to demand_node's stochastic-time penalty_up (same in both runs).  Each roll mints
    branch periods; the 2-D map has rows only for ``period1``, so a branch period must take its anchor's values
    (the anchor inheritance of ``broadcast_to_period_time``).  The stochastic-time node keeps its branch values,
    read from the ``pdtNode`` emit (``_param_shapes.STOCHASTIC_TIME_PARAMS``)."""
    from tests.model.test_stochastic_time_params import (
        AT_ROLL, ROLLING, STOCH_NODE, STOCH_UNIT, _assert_branch_values, _cells, _r3, _run,
    )

    hydro = {k: v for k, v in NODE_BASE.items() if k[0] == "hydro_reservoir"}
    penalty = [["node", "demand_node", "penalty_up", _r3(10000.0, AT_ROLL, True)]]
    as_2d = _run(tmp_path_factory, ROLLING, _node_values("2d", T168, [PERIOD], hydro) + penalty,
                 STOCH_UNIT + STOCH_NODE)
    as_1d = _run(tmp_path_factory, ROLLING, _node_values("1d", T168, [PERIOD], hydro) + penalty,
                 STOCH_UNIT + STOCH_NODE)
    rolls = [k for k in as_2d if "_roll_" in k and not is_realization(k)]
    assert len(rolls) == 7, list(as_2d)
    for name in rolls:
        step = as_2d[name]
        branch_periods = set(_frame(step.flex_data.dt)["d"].to_list()) - {PERIOD}
        assert bool(branch_periods) == (name != rolls[-1]), name  # the last roll is its jump only (4.7.0)
        for field in ("p_node_availability", "p_state_self_discharge"):
            cells = _node_cells(getattr(step.flex_data, field), step.flex_data.dt).filter(
                pl.col("n") == "hydro_reservoir")
            assert branch_periods <= set(cells["d"].to_list()), (name, field)
        _assert_branch_values(_cells(step, "p_penalty_up", ["n"]), ("demand_node",), 10000.0,
                              periods=branch_periods)
    _assert_node_steps_equal(as_2d, as_1d, fields=("p_node_availability", "p_state_self_discharge",
                                                   "p_penalty_up"), steps=rolls)


def _csv_dump_pdt_node(tmp_path_factory, shape: str) -> pl.DataFrame:
    """Run ``1week_rolling`` (node values of *shape*) with ``csv_dump=True`` and snapshot the last roll's Provider the way ``--csv-dump``
    does (``cmd_run_flextool``); return that dump's ``solve_data/pdtNode.csv`` rows of the ``NODE_BASE``
    (node, param) pairs, sorted."""
    from flextool.engine import run_chain_from_db

    alt = f"c8_dump_{shape}"
    url, scen = make_db(tmp_path_factory, alt=alt, values=_node_values(shape, T168, [PERIOD]), base_chain=ROLL_CHAIN,
                        fixture_json=_deterministic_rolling_json(tmp_path_factory, alt))
    work = tmp_path_factory.mktemp(f"{alt}_w")
    steps = run_chain_from_db(url, scen, work_folder=work, keep_solutions=True, csv_dump=True)
    last = next(reversed(list(steps.values())))
    assert "_roll_" in next(reversed(list(steps))), list(steps)
    last.flex_data_provider.snapshot_processed_inputs(work)
    pairs = pl.DataFrame({"node": [n for n, _ in NODE_BASE], "param": [p for _, p in NODE_BASE]})
    dump = pl.read_csv(work / "solve_data" / "pdtNode.csv", infer_schema_length=0)
    return (dump.join(pairs, on=["node", "param"], how="semi")
                .with_columns(pl.col("value").cast(pl.Float64))
                .sort("node", "param", "period", "time"))


def test_csv_dump_pdt_node_shows_period_time_2d_maps(tmp_path_factory) -> None:
    """``--csv-dump`` of a roll: ``solve_data/pdtNode.csv`` shows a 2-D period x time map of node availability,
    self_discharge_loss and penalties exactly like the equivalent 1-D time map, i.e. the authored value at each
    (period1, t) of the roll — not the class default."""
    as_2d = _csv_dump_pdt_node(tmp_path_factory, "2d")
    as_1d = _csv_dump_pdt_node(tmp_path_factory, "1d")
    assert as_2d.height > 0
    assert set(as_2d.select("node", "param").unique().iter_rows()) == set(NODE_BASE)
    authored = {k: _mild_curve(b, T168) for k, b in NODE_BASE.items()}
    for node, param, _period, t, v in as_2d.iter_rows():
        assert v == pytest.approx(authored[(node, param)][t], rel=1e-12), (node, param, t, v)
    assert as_2d.equals(as_1d)


# ---------------------------------------------------------------------------
# Item 73: a 1-D ``profile`` map without an index name (Spine's silent ``x``) whose keys are periods is a period
# map (it read as a time map and gave 0 in every cell).  Rule (``_profiles._silent_map_tier`` per solve,
# ``validate_period_keys`` once per run):
#     keys hit the solve's periods, none of its time steps     -> period map: cell (d, t) = map[d]
#     keys hit periods AND time steps of the model (or a key is both) -> error naming the profile, the
#                                                                 parameter and the alternative
#     a period map without a value for some model periods     -> one warning per run naming those periods;
#                                                                 the profile is 0 there
# Oracle values (specs/bugfix/v1/oracle.md, item 73): 0.35 on every (d, t) of every roll / of the single solve
# (= the scalar 0.35 run and the ``index_name: period`` twin); nested sub-solve invest_5weeks_<p> takes map[p].


def _profile_cells_all(step, profile: str) -> pl.DataFrame:
    """``p_profile_value`` of *profile* on every ``(d, t)`` of the step's ``dt`` (a missing cell fails)."""
    grid = _frame(step.flex_data.dt).select("d", "t").unique()
    cells = _frame(step.flex_data.p_profile_value).filter(pl.col("f") == profile)
    joined = grid.join(cells.select("d", "t", "value"), on=["d", "t"], how="left")
    assert joined["value"].null_count() == 0, joined.filter(pl.col("value").is_null())
    return joined


def _wind_value(v) -> list:
    return [["profile", "wind", "profile", v]]


@pytest.mark.parametrize("single", [False, True], ids=["rolling", "single"])
def test_silent_x_profile_period_map_reads_as_period(tmp_path_factory, single: bool) -> None:
    """73-a / 73-b: wind = silent-x {period1: 0.35} -> 0.35 in every (d, t) of every roll (rolling) or of the
    single solve; parameters and objective equal the scalar 0.35 run and the ``index_name: period`` twin."""
    silent = _roll(tmp_path_factory, _wind_value(pmap({PERIOD: 0.35}, None)), single=single)
    labelled = _roll(tmp_path_factory, _wind_value(pmap({PERIOD: 0.35})), single=single)
    constant = _roll(tmp_path_factory, _wind_value(scalar(0.35)), single=single)
    if single:
        assert len(silent) == 1
    else:
        _assert_rolls(silent)
        assert len(silent) == 7, list(silent)
    assert list(silent) == list(labelled) == list(constant)
    for name, step in silent.items():
        cells = _profile_cells_all(step, "wind")
        assert set(cells["value"]) == {0.35}, name
        if single:
            assert cells.height == 168
        for twin in (labelled[name], constant[name]):
            assert _canon(step.flex_data.p_profile_value).equals(_canon(twin.flex_data.p_profile_value)), name
            assert step.solution.obj == pytest.approx(twin.solution.obj, rel=1e-9), name


NESTED_WIND = {"p2020": 0.30, "p2025": 0.35, "p2030": 0.40, "p2035": 0.45}


def _nested_profile(tmp_path_factory, value: list, *, cache: bool = True) -> dict:
    """The nested vehicle (sub-solves ``invest_5weeks_<p>``) with wind_profile = *value* only."""
    values = [["profile", "wind_profile", "profile", value],
              ["solve", "invest_5weeks", "contains_solves",
               b64({"type": "array", "value_type": "str", "data": []}, "array")]]
    key = json.dumps(["nested_profile", values])
    if not cache or key not in _RUNS:
        url, scen = make_db(tmp_path_factory, alt=f"c73_{len(_RUNS)}", values=values, base_chain=NESTED_CHAIN,
                            fixture_json=TESTS_JSON)
        steps = run(tmp_path_factory, url, scen)
        if not cache:
            return steps
        _RUNS[key] = steps
    return _RUNS[key]


def test_silent_x_profile_period_map_on_nested_investment_sub_solves(tmp_path_factory) -> None:
    """73-c: wind_profile = silent-x {p2020: .30, p2025: .35, p2030: .40, p2035: .45} -> every cell (d, t) of
    every sub-solve is map[d]; equal to the ``index_name: period`` twin (parameters and objective)."""
    silent = _nested_profile(tmp_path_factory, pmap(NESTED_WIND, None))
    labelled = _nested_profile(tmp_path_factory, pmap(NESTED_WIND))
    assert list(silent) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    assert list(silent) == list(labelled)
    for name, step in silent.items():
        cells = _profile_cells_all(step, "wind_profile")
        assert name.rsplit("_", 1)[1] in set(cells["d"]), name  # the sub-solve's own period
        for d, v in cells.select("d", "value").iter_rows():
            assert v == pytest.approx(NESTED_WIND[d], rel=1e-12), (name, d)
        twin = labelled[name]
        assert _canon(step.flex_data.p_profile_value).equals(_canon(twin.flex_data.p_profile_value)), name
        assert step.solution.obj == pytest.approx(twin.solution.obj, rel=1e-9), name


def test_silent_x_profile_missing_periods_warns_once(tmp_path_factory) -> None:
    """73-g (O1): wind_profile = {p2020: 0.3} only -> sub-solve p2020 reads 0.3, the sub-solves of p2025, p2030
    and p2035 read 0 (a profile without a value is 0), and one warning per run names the profile, the parameter,
    the alternative and the missing periods.  The ``index_name: period`` twin warns the same and gives the same
    parameters and objectives."""
    runs = {}
    for label in (None, "period"):
        with capture_coded() as got:
            steps = _nested_profile(tmp_path_factory, pmap({"p2020": 0.3}, label), cache=False)
        warned = [call.details for call in got.calls if call.code == "W-0310"]
        assert len(warned) == 1 and list(warned[0]) == ["wind_profile"], warned
        assert warned[0]["wind_profile"].startswith("alternative 'c73_"), warned
        assert warned[0]["wind_profile"].endswith("no value for p2025, p2030, p2035"), warned
        runs[label] = steps
    silent, labelled = runs[None], runs["period"]
    assert list(silent) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    for name, step in silent.items():
        cells = _profile_cells_all(step, "wind_profile")
        for d, v in cells.select("d", "value").iter_rows():
            assert v == (0.3 if d == "p2020" else 0.0), (name, d, v)
        twin = labelled[name]
        assert _canon(step.flex_data.p_profile_value).equals(_canon(twin.flex_data.p_profile_value)), name
        assert step.solution.obj == pytest.approx(twin.solution.obj, rel=1e-9), name


def _input_check(tmp_path_factory, alt: str, values: list, *, nested: bool = False) -> None:
    """``input_derivation.run`` of the rolling (or nested) vehicle with *values* (raises on an input error)."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_derivation import run as input_derivation_run

    if nested:
        url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=NESTED_CHAIN,
                            fixture_json=TESTS_JSON)
    else:
        url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=ROLL_CHAIN,
                            fixture_json=_deterministic_rolling_json(tmp_path_factory, alt))
    input_derivation_run(url, FlexDataProvider(), scenario_name=scen, work_folder=tmp_path_factory.mktemp(f"{alt}_in"))


@pytest.mark.parametrize(("profile", "keys", "nested"), [
    ("wind", {PERIOD: 0.3, "t0001": 0.5}, False),
    ("wind_profile", {"p2020": 0.3, "t0001": 0.5}, True),
], ids=["rolling", "nested"])
def test_silent_x_profile_with_period_and_time_keys_is_an_error(tmp_path_factory, profile, keys, nested) -> None:
    """73-d (O7): a silent-x map mixing a period and a time step stops the run before any solve, naming the
    profile, the parameter and the alternative, and asking for the index name."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    alt = f"c73d_{'n' if nested else 'r'}"
    with pytest.raises(FlexToolConfigError) as err:
        _input_check(tmp_path_factory, alt, [["profile", profile, "profile", pmap(keys, None)]], nested=nested)
    text = str(err.value)
    assert (f"profile '{profile}', parameter 'profile' (alternative '{alt}'): the map keys match both periods and "
            "time steps of the model; set the map's index name to 'period' or 'time'") in text, text
    assert text.count("match both periods and time steps") == 1, text


def test_silent_x_profile_key_that_is_a_period_and_a_timestep_is_an_error(tmp_path_factory) -> None:
    """O9: with t0001 in model.periods_available, a silent-x {t0001: 0.5} is both a period and a time step map:
    the same error as mixed keys."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    values = [["model", "flextool", "periods_available", b64({"value_type": "str", "data": ["t0001"]}, "array")],
              ["profile", "wind", "profile", pmap({"t0001": 0.5}, None)]]
    with pytest.raises(FlexToolConfigError) as err:
        _input_check(tmp_path_factory, "c73_o9", values)
    assert ("profile 'wind', parameter 'profile' (alternative 'c73_o9'): the map keys match both periods and time "
            "steps of the model") in str(err.value), str(err.value)


def test_silent_x_profile_key_that_is_no_period_is_an_error(tmp_path_factory) -> None:
    """73-e (pinning; passed before item 73): silent-x {foo: 0.5} -> 'foo' is not a period, with the
    periods_available hint."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError) as err:
        _input_check(tmp_path_factory, "c73_e", _wind_value(pmap({"foo": 0.5}, None)))
    text = str(err.value)
    assert "profile 'wind', parameter 'profile' (alternative 'c73_e'): map key 'foo' is not a period" in text, text
    assert "add it to model.periods_available" in text, text


def test_silent_x_profile_period_map_in_stochastic_rolling(tmp_path_factory) -> None:
    """73-f (O8): in the stochastic ``1_week_rolling_wind`` (branches on, wind not in a stochastic group), wind =
    silent-x {period1: 0.35} gives 0.35 in every cell of every roll, the branch periods included; parameters and
    objective equal the scalar 0.35 run in the same stochastic setup."""
    from tests.model.test_stochastic_time_params import ROLLING, STOCH_NODE, STOCH_UNIT, _run

    silent = _run(tmp_path_factory, ROLLING, _wind_value(pmap({PERIOD: 0.35}, None)), STOCH_UNIT + STOCH_NODE)
    constant = _run(tmp_path_factory, ROLLING, _wind_value(scalar(0.35)), STOCH_UNIT + STOCH_NODE)
    assert list(silent) == list(constant)
    rolls = [k for k in silent if "_roll_" in k and not is_realization(k)]
    assert len(rolls) == 7, list(silent)
    for name, step in silent.items():
        cells = _profile_cells_all(step, "wind")
        assert set(cells["value"]) == {0.35}, name
        if name in rolls:
            # branch periods present, except in the last roll, its jump only since 4.7.0
            assert bool(set(cells["d"]) - {PERIOD}) == (name != rolls[-1]), name
        twin = constant[name]
        assert _canon(step.flex_data.p_profile_value).equals(_canon(twin.flex_data.p_profile_value)), name
        assert step.solution.obj == pytest.approx(twin.solution.obj, rel=1e-9), name
