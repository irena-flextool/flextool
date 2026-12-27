"""Online units without ``min_load``; ``min_load_efficiency`` defaults (#70).

``min_load`` is the minimum-load floor's parameter: no value means 0 (no floor).  An online unit needs no
``min_load``, and a ``min_load_efficiency`` unit reads

    section[p,d,t] = min_load · (1/eta_min − 1/eta) / (1 − min_load)   (0 for a flat curve, eta_min = eta)
    slope[p,d,t]   = 1/eta − section = (1/eta − min_load/eta_min) / (1 − min_load)
    eta = efficiency (default 1);  min_load = 0 where not authored;
    eta_min = efficiency_at_min_load where given, else efficiency (a flat curve)

``process_minload`` (the floor's units) = units with ``min_load > 0``.

Before the fix an online unit without any ``min_load`` in the model stopped the build (``p_min_load`` was an
online gate field); a ``min_load_efficiency`` unit without ``min_load`` stopped it on ``p_slope`` / ``p_section``
or, next to other ``min_load_efficiency`` units, lost its slope row and used no fuel; a unit without
``efficiency`` lost its section row; a ``min_load_efficiency`` unit without ``min_load`` got a floor row; a unit
with ``min_load > 0`` and no ``efficiency_at_min_load`` used no fuel on single / stochastic solves and a wrong
curve in rolls.

Two models hold the cases, each a unit of 100 MW with an efficiency of its own beside the fixture's units:
:data:`WITHOUT` gives no unit a ``min_load``, :data:`WITH` gives it to some.  Each is solved as

- ``single``: ``tests/fixtures/tests.json`` init / west / coal, ``y2020_2day_dispatch`` (48 h);
- ``roll``: the same in two rolls of 24 h (a roll reads its parameters on a path of its own);
- ``stoch``: ``stochastics.json`` ``2_day_stochastic_dispatch`` (branch periods).
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests._support.coded_warnings import capture_coded
from tests.db_utils import FIXTURES, b64_map, scenario_chain
from tests.engine._lp_rows import assert_same_lp, lp_by_name
from tests.engine._unit_db import PLANT_CHAIN, RunCache, b64, make_db, run, unitsize, utf8

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SOLVE = "y2020_2day_dispatch"
_STOCHASTICS = FIXTURES / "stochastics.json"
_ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(24.0)],
          ["solve", SOLVE, "rolling_solve_jump", b64(24.0)]]
#: vehicle -> (options of the run, the node that the units feed, the efficiency of its ``coal_plant``, values of the
#: solve, number of solves).  Every unit burns from ``coal_market``.
VEHICLES = {
    "single": (dict(base_chain=PLANT_CHAIN), "west", 0.4, [], 1),
    "roll": (dict(base_chain=PLANT_CHAIN), "west", 0.4, _ROLLS, 2),
    "stoch": (dict(base_chain=scenario_chain(_STOCHASTICS, "2_day_stochastic_dispatch"), fixture_json=_STOCHASTICS),
              "demand_node", 0.9, [], 1),
}
SIZE = 100.0
LINEAR = {"startup_method": "linear"}
CURVE = {**LINEAR, "conversion_method": "min_load_efficiency"}
T48 = tuple(f"t{i:04d}" for i in range(1, 49))
FIRST = T48[:12]


def _rows(sink: str, units: dict[str, dict]) -> tuple[list, list]:
    """``(entities, values)`` of *units* ``{name: {parameter: value}}``: 100 MW each, coal_market -> *sink*."""
    entities = [row for u in units for row in (["unit", u, None], ["unit__inputNode", [u, "coal_market"], None],
                                               ["unit__outputNode", [u, sink], None])]
    return entities, [["unit", u, name, value if isinstance(value, list) else b64(value)]
                      for u, params in units.items() for name, value in {"existing": SIZE, **params}.items()]


def _run(tmp_path_factory, veh: str, units: dict[str, dict]) -> dict:
    options, sink, _eta, solve, n_solves = VEHICLES[veh]
    entities, values = _rows(sink, units)
    steps, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"min_load_{veh}", values=[*solve, *values],
                                          entities=entities, **options)
    assert len(steps) == n_solves, list(steps)
    return steps


def _fuel_in_the_lp(step, veh: str, units) -> dict[str, dict[str, tuple[float, float]]]:
    """unit -> time step -> its fuel ``(per MWh of output, per hour and MW online)`` as the objective charges it: the
    costs of its flow and online variables over the fuel's price in that step, which the constant-efficiency
    ``coal_plant`` pays too (cost = price · size / efficiency)."""
    _options, sink, eta, _solve, _n = VEHICLES[veh]
    cols = lp_by_name(step.flex_data)[1]
    out: dict = {}
    for d, t in utf8(step.flex_data.dt).select("d", "t").iter_rows():
        price = cols[f"v_flow[coal_plant,coal_market,{sink},{d},{t}]"][2] * eta / unitsize(step, "coal_plant")
        assert price > 0.0
        for u in units:
            (online,) = [cols[c][2] for c in (f"v_online_{kind}[{u},{d},{t}]" for kind in ("linear", "integer"))
                         if c in cols]
            pair = cols[f"v_flow[{u},coal_market,{sink},{d},{t}]"][2] / SIZE / price, online / SIZE / price
            assert out.setdefault(u, {}).setdefault(t, pair) == pytest.approx(pair, rel=1e-12), (u, d, t)
    return out


def _floors(step) -> dict[str, set[float]]:
    """unit -> the minimum loads that its floor rows ``flow ≥ min_load · online`` hold (every step has a row)."""
    out: dict = {}
    for name, (lower, upper, terms) in lp_by_name(step.flex_data)[0].items():
        if name.startswith("minFlow_"):
            u, d, t = name[name.index("[") + 1:-1].split(",")
            (flow,) = [v for c, v in terms.items() if c.startswith(f"v_flow[{u},")]
            assert (lower, upper, flow, len(terms)) == (0.0, float("inf"), 1.0, 2), (name, terms)
            out.setdefault(u, {})[(d, t)] = -terms[f"v_online_linear[{u},{d},{t}]"]
    assert all(len(rows) == step.flex_data.dt.height for rows in out.values())
    return {u: set(rows.values()) for u, rows in out.items()}


# ---------------------------------------------------------------------------
# No min_load anywhere

#: Fuel per MWh 1 / efficiency, none for being online, no floor.  ``low``'s efficiency at a minimum load of 0 has no
#: effect.
WITHOUT = {
    "linear": {**LINEAR, "efficiency": 0.41},
    "integer": {"startup_method": "integer", "efficiency": 0.42},
    "timed": {**LINEAR, "efficiency": 0.43, "minimum_time_method": "min_uptime", "min_uptime": 3.0},
    "curve": {**CURVE, "efficiency": 0.44},
    "low": {**CURVE, "efficiency": 0.45, "efficiency_at_min_load": 0.3},
}


@pytest.mark.parametrize("veh", list(VEHICLES))
def test_online_units_without_min_load(tmp_path_factory, veh) -> None:
    """The model builds, solves and is the one with ``min_load`` 0 given to every unit.  Before: ``feature 'online' …
    not populated (None): ['p_min_load']``, and for the two curves a crash on ``p_slope``."""
    steps = _run(tmp_path_factory, veh, WITHOUT)
    given = _run(tmp_path_factory, veh, {u: {**params, "min_load": 0.0} for u, params in WITHOUT.items()})
    for name, step in steps.items():
        assert step.flex_data.p_min_load is None and given[name].flex_data.p_min_load is not None
        for fd in (step.flex_data, given[name].flex_data):
            assert fd.process_minload is None
        assert _floors(step) == {}
        for u, per_step in _fuel_in_the_lp(step, veh, WITHOUT).items():
            expected = pytest.approx((1.0 / WITHOUT[u]["efficiency"], 0.0), rel=1e-9)
            assert all(pair == expected for pair in per_step.values()), (name, u)
        assert_same_lp(step, given[name])


def test_a_model_of_one_online_unit_needs_no_min_load(tmp_path_factory) -> None:
    """The same without any ``min_load_efficiency`` unit, whose curve reads the minimum loads as well."""
    (step,) = _run(tmp_path_factory, "single", {"linear": WITHOUT["linear"]}).values()
    assert (step.flex_data.p_min_load, step.flex_data.p_section, _floors(step)) == (None, None, {})


# ---------------------------------------------------------------------------
# Some units with min_load

def _over_time(value: float, steps: tuple[str, ...] = T48) -> list:
    """A time map; every ``efficiency_at_min_load`` of :data:`WITH` is one, so the parameter has that shape alone (a
    constant alone: ``low`` of :data:`WITHOUT`)."""
    return b64_map(dict.fromkeys(steps, value), "time")


#: Hand values ``(slope, section)``, with s = min_load · (1/eta_min − 1/eta) / (1 − min_load) and slope 1/eta − s:
#: full     0.4 · (10/3 − 2) / 0.6 = 8/9;  2 − 8/9 = 10/9
#: none     no min_load: 1/0.45 and 0
#: default  no efficiency (1): 0.3 · (1/0.8 − 1) / 0.7 = 3/28;  25/28
#: flat     no efficiency_at_min_load: 1/0.9 and 0, to the bit
#: partly   efficiency_at_min_load 0.35 on t0001-t0012 only: 0.2 · (20/7 − 5/2) / 0.8 = 5/56;  5/2 − 5/56 = 135/56;
#:          then its efficiency, a flat curve: 5/2 and 0
#: zero     constant efficiency, min_load 0: 1/0.46 and 0
WITH = {
    "full": {**CURVE, "efficiency": 0.5, "efficiency_at_min_load": _over_time(0.3), "min_load": 0.4},
    "none": {**CURVE, "efficiency": 0.45, "efficiency_at_min_load": _over_time(0.3)},
    "default": {**CURVE, "efficiency_at_min_load": _over_time(0.8), "min_load": 0.3},
    "flat": {**CURVE, "efficiency": 0.9, "min_load": 0.3},
    "partly": {**CURVE, "efficiency": 0.4, "min_load": 0.2, "efficiency_at_min_load": _over_time(0.35, FIRST)},
    "zero": {**LINEAR, "efficiency": 0.46, "min_load": 0.0},
}
FUEL = {"full": (10 / 9, 8 / 9), "none": (1 / 0.45, 0.0), "default": (25 / 28, 3 / 28), "flat": (1 / 0.9, 0.0),
        "zero": (1 / 0.46, 0.0)}


@pytest.mark.parametrize("veh", list(VEHICLES))
def test_curves_and_floors_next_to_units_with_min_load(tmp_path_factory, veh) -> None:
    """Before (stoch): ``none`` had no slope row and used no fuel, ``default`` crashed on ``p_section``, ``flat`` used no
    fuel; (roll) ``none`` had no section row and ``flat`` the curve of an ``efficiency_at_min_load`` of 0; ``none``
    had a floor row in each step.  A flat curve is a natural default: no warning."""
    with capture_coded() as got:
        steps = _run(tmp_path_factory, veh, WITH)
    assert "W-0200" not in got.codes()
    seen = set()
    for name, step in steps.items():
        fd = step.flex_data
        fuel = _fuel_in_the_lp(step, veh, WITH)
        for u, expected in FUEL.items():
            assert all(pair == pytest.approx(expected, rel=1e-9, abs=1e-12) for pair in fuel[u].values()), (name, u)
        for t, pair in fuel["partly"].items():
            expected = (135 / 56, 5 / 56) if t in FIRST else (5 / 2, 0.0)
            assert pair == pytest.approx(expected, rel=1e-9, abs=1e-12), (name, t)
            seen.add(expected)
        assert _floors(step) == {"full": {0.4}, "default": {0.3}, "flat": {0.3}, "partly": {0.2}}, name
        # A flat curve is exact: slope 1/efficiency and section 0 to the bit (a float residue of the section,
        # -2.2e-16 for efficiency 0.9, reached the objective as a 16-decade cost range and HiGHS failed, #140).
        for param, value in ((fd.p_slope, 1.0 / 0.9), (fd.p_section, 0.0)):
            rows = utf8(param.frame)
            assert rows.filter(rows["p"] == "flat")["value"].to_list() == [value] * fd.dt.height, name
    assert len(seen) == 2, "steps with and without a value of the map"


# ---------------------------------------------------------------------------
# Read-time checks of the min_load_efficiency curve inputs


def test_impossible_curves_stop_the_run(tmp_path_factory) -> None:
    """``efficiency_at_min_load`` ≤ 0 (an infinite slope on single / stochastic solves, a flat curve in rolls) and
    ``min_load`` ≥ 1 (a division by 1 − min_load = 0) on a min_load_efficiency unit are refused when the input is read,
    each unit in the one message, a constant and any value of a map.  A constant_efficiency unit with ``min_load`` 1
    (full load only) and a curve just inside the range are not."""
    entities, values = _rows("west", {
        "eta_0": {**CURVE, "min_load": 0.3, "efficiency_at_min_load": 0.0},
        "eta_map": {**CURVE, "min_load": 0.3, "efficiency_at_min_load": b64_map({"t0001": 0.3, "t0002": -0.1}, "time")},
        "load_1": {**CURVE, "efficiency_at_min_load": 0.3, "min_load": 1.0},
        "load_map": {**CURVE, "efficiency_at_min_load": 0.3, "min_load": b64_map({"t0001": 0.3, "t0002": 1.0}, "time")},
        "ok_curve": {**CURVE, "efficiency_at_min_load": 0.3, "min_load": 0.99},
        "ok_constant": {**LINEAR, "min_load": 1.0}})
    url, scenario = make_db(tmp_path_factory, alt="curve_check", values=values, base_chain=PLANT_CHAIN, entities=entities)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scenario)
    below_1 = "must be below 1 for a min_load_efficiency unit (use constant_efficiency for a unit that only runs at full load)"
    assert ("unit 'eta_0': efficiency_at_min_load 0 must be above 0; "
            "unit 'eta_map': efficiency_at_min_load [0.3, -0.1] must be above 0; "
            f"unit 'load_1': min_load 1 {below_1}; unit 'load_map': min_load [0.3, 1] {below_1}.") in str(err.value)
    assert "ok_" not in str(err.value)
