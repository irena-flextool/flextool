"""``large_failure_method``: how much of a unit, a storage or a connection the large-failure reserve covers (``engine/model/_failure.py``).

Hand values, per hour.  ``plant``, 3 subunits of 100 MW at 10 CUR/MWh with ``large_failure_ratio`` 1, serves a town alone.  No other plant holds
reserve, and a shortfall costs 1 CUR/MW, less than any other plant's energy: the shortfall is F − own, F = what the method says that
fails (own reserve included) and own = the reserve that the plant holds.  x = the output, X = 100, n = the subunits available.

* **no own reserve** (``max_share`` 0), x = 0, 90, 240, 300::

      whole_flow                x                            0    90   240   300
      equal_subunit_share       x / 3                        0    30    80   100
      full_subunit_always       X                          100   100   100   100
      full_subunit_when_online  X while a subunit is online  0   100   100   100
      exact_subunit             min(x, X)                    0    90   100   100

  *full_subunit_when_online* with linear start-ups or without them is *full_subunit_always*.
* **one of three away** (``availability`` 2/3), x = 0, 90, 200: x; x / 2 = 0, 45, 100; the others as above.
* **own reserve**: the plant can hold 0.1 · 300 = 30 MW, and a timeseries asks for 30, so the shortfall is max(30, F) − own.  It holds 30
  where it has room, 0 at x = 300.  F = 30, 120, 270 | 10, 40, 90 | 100, 100, 100 | 100, 100, 100 | 30, 100, 100 at x = 0, 90, 240, so F − 30 (at
  least 0), and max(30, x or X) at 300.  *full_subunit_when_online* at x = 0: with a subunit online F would be 100 (70 short), without one
  there is no reserve and 30 are short.
* **none available, less than one available**: ``availability`` 0 and 0.2 (60 MW): 0 and 60 for the methods with X, the output 0 and 60 for the others.
* **a storage** of 2 subunits of 100 MW that discharges 0, 60, 200 (up) or charges as much (down): the flow, X, half of the flow.
* **a connection** of 2 circuits of 100 MW: the flow, or half of it; with one of the two away the flow.
"""
from __future__ import annotations

import pytest

from flextool.engine.solve._solver_dispatch import integer_variables
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._failure import _hours
from flextool.engine.model._reserve import reserve_shortfall_scale
from flextool.engine.preprocess._reserve_methods import LARGE_FAILURE_METHODS
from flextool.update_flextool.db_migration.v91 import V91_FAILURE_METHODS
from tests.db_utils import named_apart, scenario_chain
from tests.engine._unit_db import b64, utf8
from tests.engine.test_reserve_equal_share import _RUNS, AVAILABLE, PROVIDER, SOLVE, _link, _mw, _near, _report, _run, _times, _town

pytestmark = pytest.mark.solver

WHOLE, SHARE, ALWAYS, ONLINE, EXACT = METHODS = (
    "whole_flow", "equal_subunit_share", "full_subunit_always", "full_subunit_when_online", "exact_subunit")
STARTUPS = ("no_startup", "linear", "integer")
GROUP = ["reserve__upDown__group", ["rs", "up", "g"]]


def _penalty(rows: tuple[list, list], value: float = 1.0) -> tuple[list, list]:
    return rows[0], [[*v[:3], b64(value)] if v[2] == "penalty_reserve" else v for v in rows[1]]


def _plant(load: list[float], method: str, startup: str, *, share: float = 0.0, **plant) -> tuple[list, list]:
    rows = _penalty(_town(load, plant={"startup_method": startup, "large_failure_method": method, **plant}, share=share, g2_share=0.0))
    if share == 0.0:
        return rows
    return rows[0], [[*v[:3], b64("timeseries_and_large_failure")] if v[2] == "reserve_method" else v for v in rows[1]] + [[*GROUP, "reservation", b64(30.0)]]


#: ``{case: {method: shortfall}}``; the steps have the loads of :func:`_loads`.
LOADS = {"plain": [0.0, 90.0, 240.0, 300.0], "away": [0.0, 90.0, 200.0, 200.0], "own": [0.0, 90.0, 240.0, 300.0]}
EXPECTED = {
    "plain": {WHOLE: (0.0, 90.0, 240.0, 300.0), SHARE: (0.0, 30.0, 80.0, 100.0), ALWAYS: (100.0,) * 4, ONLINE: (0.0, 100.0, 100.0, 100.0),
              EXACT: (0.0, 90.0, 100.0, 100.0)},
    "away": {WHOLE: (0.0, 90.0, 200.0, 200.0), SHARE: (0.0, 45.0, 100.0, 100.0), ALWAYS: (100.0,) * 4, ONLINE: (0.0, 100.0, 100.0, 100.0),
             EXACT: (0.0, 90.0, 100.0, 100.0)},
    "own": {WHOLE: (0.0, 90.0, 240.0, 300.0), SHARE: (0.0, 10.0, 60.0, 100.0), ALWAYS: (70.0, 70.0, 70.0, 100.0), ONLINE: (30.0, 70.0, 70.0, 100.0),
            EXACT: (0.0, 70.0, 70.0, 100.0)},
}


def _cases() -> dict:
    kinds = {"plain": {}, "away": {"availability": AVAILABLE}, "own": {"share": 0.1}}
    return {f"{kind}{METHODS.index(method)}{startup[:2]}": _plant(LOADS[kind], method, startup, **extra)
            for kind, extra in kinds.items() for method in METHODS for startup in STARTUPS}


@pytest.mark.parametrize("startup", STARTUPS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["plain", "away", "own"])
def test_what_fails_of_three_subunits(tmp_path_factory, kind, method, startup) -> None:
    solved, _folder = _run(tmp_path_factory, "lfm", _cases(), 4, [["solve", SOLVE, "solver_mip_gap", b64(0.0)]])
    (step,) = solved.values()
    case = f"{kind}{METHODS.index(method)}{startup[:2]}"
    counts_as = ALWAYS if method == ONLINE and startup != "integer" else method
    assert _mw(step, f"plant_{case}") == _near(*LOADS[kind])
    assert _report(step, case, "shortfall") == _near(*EXPECTED[kind][counts_as])


def test_what_the_methods_add_to_the_problem(tmp_path_factory) -> None:
    """Yes/no variables only for *exact_subunit* (one per step, one a requirement) and *full_subunit_when_online* with integer start-ups; the scale of
    the shortfall is the most that can fail."""
    solved, _folder = _run(tmp_path_factory, "lfm", _cases(), 4, [["solve", SOLVE, "solver_mip_gap", b64(0.0)]])
    (step,) = solved.values()
    found = {name: set(utf8(step.solution._vars[name].frame.select("p"))["p"]) for name in ("v_full_unit_fails", "v_any_subunit_online")}
    assert set(found) <= integer_variables(step.solution)
    kinds = ("plain", "away", "own")
    assert found["v_full_unit_fails"] == {f"plant_{kind}{METHODS.index(EXACT)}{startup[:2]}" for kind in kinds for startup in STARTUPS}
    assert found["v_any_subunit_online"] == {f"plant_{kind}{METHODS.index(ONLINE)}in" for kind in kinds}
    scale = {g: v for g, t, v in utf8(reserve_shortfall_scale(step.flex_data).frame.lazy().collect()).select("g", "t", "value").iter_rows() if t == "t0002"}
    assert {m: scale[f"g_plain{METHODS.index(m)}in"] for m in METHODS} == {
        WHOLE: pytest.approx(300.0), **{m: pytest.approx(100.0) for m in METHODS[1:]}}


def test_less_than_one_subunit_available(tmp_path_factory) -> None:
    """``availability`` 0 and 0.2 (0.6 of a subunit): what is there fails, with *full_subunit_always* also where the plant stands still (third step)."""
    cases = {f"m{i}": _plant([0.0, 60.0, 0.0], method, "integer", availability=[0.0, 0.2, 0.2]) for i, method in enumerate(METHODS)}
    solved, _folder = _run(tmp_path_factory, "lfm_less", cases, 3)
    (step,) = solved.values()
    assert {m: _report(step, f"m{i}", "requirement_n_1") for i, m in enumerate(METHODS)} == {
        m: _near(0.0, 60.0, 60.0 if m == ALWAYS else 0.0) for m in METHODS}
    assert _report(step, f"m{METHODS.index(ALWAYS)}", "shortfall") == _near(0.0, 60.0, 60.0)


def test_one_subunit_needs_no_variable_of_its_own(tmp_path_factory) -> None:
    """A plant of one subunit: the units online are the yes/no variable."""
    solved, _folder = _run(tmp_path_factory, "lfm_one", {"o": _plant([0.0, 40.0], ONLINE, "integer", existing=1.0)}, 2)
    (step,) = solved.values()
    assert "v_any_subunit_online" not in step.solution._vars
    assert _report(step, "o", "shortfall") == _near(0.0, 100.0)


# ─── solves that leave integers out ────────────────────────────────────────


@pytest.mark.parametrize("level", ["integers", "integers_min_limits", "online"])
def test_without_integers_a_full_subunit_always_fails(tmp_path_factory, level) -> None:
    cases = {f"m{METHODS.index(m)}": _plant([0.0, 90.0], m, "integer") for m in (ONLINE, EXACT, SHARE)}
    solved, _folder = _run(tmp_path_factory, f"lfm_{level}", cases, 2, [["solve", SOLVE, "reduce_unit_detail_method", b64(level)]])
    (step,) = solved.values()
    assert not integer_variables(step.solution)
    assert {c: _report(step, c, "shortfall") for c in cases} == {"m3": _near(100.0, 100.0), "m4": _near(100.0, 100.0), "m1": _near(0.0, 30.0)}


def _notes(monkeypatch) -> dict:
    from flextool import run_warnings

    found: dict = {}
    note = run_warnings.note
    monkeypatch.setattr(run_warnings, "note", lambda code, names=None, **kw: (found.setdefault(code, (names, kw)), note(code, names, **kw))[1])
    return found


def test_the_notes(tmp_path_factory, monkeypatch, coded_log) -> None:
    """W-0114 names the units that count otherwise than they say, W-0115 the yes/no variables of a solve of more than three days
    (the timeline has 72 hours: the limit is set to 71 here)."""
    from flextool.engine.model import _failure

    assert _failure.MANY_HOURS == 72.0
    monkeypatch.setattr(_failure, "MANY_HOURS", 71.0)
    found = _notes(monkeypatch)
    # "one" has one subunit: nothing to decide, no yes/no variable.
    cases = {"one": _plant(90.0, EXACT, "no_startup", existing=1.0), "lin": _plant(90.0, ONLINE, "linear"), "int": _plant(90.0, ONLINE, "integer"), "ex": _plant(90.0, EXACT, "no_startup"),
             "share": _plant(90.0, SHARE, "no_startup")}
    _run(tmp_path_factory, "lfm_notes", cases, 72)
    assert found["W-0114"][0] == ["plant_lin"]
    assert (found["W-0115"][0], found["W-0115"][1]["count"]) == (["plant_ex"], 72)
    assert "Note: exact_subunit adds 72 yes/no variables to the solve ('plant_ex') [W-0115]" in coded_log().splitlines()
    found.clear()
    monkeypatch.undo()
    found = _notes(monkeypatch)
    _run(tmp_path_factory, "lfm_no_notes", {c: cases[c] for c in ("int", "ex", "share")}, 72)
    assert not found.keys() & {"W-0114", "W-0115"}


def test_the_hours_of_a_solve_with_forecasts_are_those_of_one(tmp_path_factory, monkeypatch) -> None:
    """The dispatch of ``stochastics.json``: 48 hours, of which only the first are common to its forecasts."""
    from tests.engine.test_coarse_flows import STOCH

    provider, group = ["rs", "up", "coal_plant", "demand_node"], ["rs", "up", "g"]
    unit = {"existing": 4.0, "virtual_unitsize": 100.0, "large_failure_method": EXACT}
    found = _notes(monkeypatch)
    (step,) = _RUNS.get(
        tmp_path_factory, alt="lfm_forecasts", base_chain=scenario_chain(STOCH, "2_day_stochastic_dispatch"), fixture_json=STOCH,
        entities=[["upDown", "up", None], ["reserve", "rs", None], ["group", "g", None], ["group__node", ["g", "demand_node"], None],
                  ["reserve__upDown__group", group, None], [PROVIDER, provider, None]],
        values=[*(["unit", "coal_plant", name, b64(v)] for name, v in unit.items()), ["reserve__upDown__group", group, "reserve_method", b64("large_failure_only")],
                [PROVIDER, provider, "large_failure_ratio", b64(1.0)]])[0].values()
    assert step.solution._vars["v_full_unit_fails"].frame.height == step.flex_data.dt.height > 72
    assert _hours(step.flex_data) == 48.0
    assert "W-0115" not in found


@pytest.mark.parametrize("limit, named", [({"invest_method": "invest_no_limit"}, True), ({"invest_method": "invest_total", "invest_max_total": 300.0}, False)])
def test_a_warning_where_one_subunit_is_too_small_a_part_of_all(tmp_path_factory, coded_log, limit, named) -> None:
    """Subunits of 1 MW without a limit: a million (``max_flow_for_unconstrained_variables``) can be online, and one of them is 1e-6 of that."""
    _build_then_dispatch(tmp_path_factory, f"lfm_many_{named}", 2.0, 0.0, ONLINE, virtual_unitsize=1.0, invest_max_total=limit.get("invest_max_total"),
                         invest_method=limit["invest_method"])
    warned = [line for line in coded_log().splitlines() if line.startswith("Warning") and "W-0116" in line]
    assert len(warned) == named and all("plant_b" in line for line in warned), warned


@pytest.mark.parametrize("cls", ["unit", "connection"])
def test_a_method_needs_the_size_of_a_subunit(tmp_path_factory, cls) -> None:
    if cls == "unit":
        rows, name = _plant(90.0, ALWAYS, "no_startup", virtual_unitsize=None, existing=300.0), "unit 'plant_e' has large_failure_method full_subunit_always"
    else:
        entities, values = _link()
        rows = entities, [v for v in values if v[2] != "virtual_unitsize"]
        name = "connection 'link_e' has large_failure_method equal_circuit_share"
    with pytest.raises(FlexToolConfigError, match=f"{name}, which needs the size of one .*virtual_unitsize above 0.*whole_flow"):
        _run(tmp_path_factory, f"lfm_error_{cls}", {"e": rows}, 1)


def test_the_methods_are_those_of_the_schema() -> None:
    assert {cls: set(methods) for cls, methods in LARGE_FAILURE_METHODS.items()} == {cls: set(m) for cls, m in V91_FAILURE_METHODS.items()}
    assert all(LARGE_FAILURE_METHODS[cls][0] == V91_FAILURE_METHODS[cls][0] == WHOLE for cls in ("unit", "storage", "connection"))


# ─── storages and connections ──────────────────────────────────────────────


def _storage(method: str, ud: str) -> tuple[list, list]:
    """Two storages of 100 MW: nothing else serves the town (up) or takes its power (down)."""
    flows = [0.0, 60.0, 200.0]
    entities, values = _penalty(_town(flows if ud == "up" else [-v for v in flows], g2_share=0.0, ud=ud))
    entities = [e for e in entities if "plant" not in e[1]] + [
        ["storage", "S", None], ["storage__node", ["S", "town"], None], ["reserve__upDown__storage", ["rs", ud, "S"], None]]
    values = [v for v in values if "plant" not in v[1]] + [
        *(["storage", "S", name, b64(v)] for name, v in {
            "storage_method": "round_trip_combined_limit", "unit_size_energy": 1000.0, "unit_size_flow": 100.0, "number_of_existing_storages": 2.0,
            "efficiency": 1.0, "storage_state_start": 0.5, "storage_start_end_method": "fix_start", "large_failure_method": method}.items()),
        ["node", "town", "penalty_down", b64(100000.0)],
        ["reserve__upDown__storage", ["rs", ud, "S"], "large_failure_ratio", b64(1.0)], ["reserve__upDown__storage", ["rs", ud, "S"], "max_share", b64(0.0)]]
    return entities, values


def test_what_fails_of_two_storages(tmp_path_factory) -> None:
    methods = {"w": WHOLE, "a": ALWAYS, "s": SHARE}
    cases = {f"{ud}{c}": _storage(method, ud) for ud in ("up", "down") for c, method in methods.items()}
    solved, _folder = _run(tmp_path_factory, "lfm_storage", cases, 3)
    (step,) = solved.values()
    for ud in ("up", "down"):
        for c, need in {"w": (0.0, 60.0, 200.0), "a": (100.0, 100.0, 100.0), "s": (0.0, 30.0, 100.0)}.items():
            assert _report(step, ud + c, "shortfall") == _near(*need), (ud, c)


def _circuits(method: str, availability: list[float]) -> tuple[list, list]:
    """The link of two circuits serves the town alone."""
    entities, values = _penalty(_link())
    changed = {("town", "inflow"): _times([0.0, -60.0, -200.0, -100.0]), ("link", "large_failure_method"): b64(method)}
    values = [[*v[:3], changed.get((v[1], v[2]), v[3]) if isinstance(v[1], str) else b64(0.0) if "g2" in v[1] and v[2] == "max_share" else v[3]]
              for v in values]
    return entities, [*values, ["connection", "link", "availability", _times(availability)]]


def test_what_fails_of_two_circuits(tmp_path_factory) -> None:
    cases = {c: _circuits(method, [1.0, 1.0, 1.0, 0.5]) for c, method in (("w", WHOLE), ("s", "equal_circuit_share"))}
    solved, _folder = _run(tmp_path_factory, "lfm_circuits", cases, 4)
    (step,) = solved.values()
    assert _report(step, "w", "shortfall") == _near(0.0, 60.0, 200.0, 100.0)
    assert _report(step, "s", "shortfall") == _near(0.0, 30.0, 100.0, 100.0)


# ─── capacity that the same solve decides ──────────────────────────────────


def _build_then_dispatch(tmp_path_factory, alt: str, load: float, existing: float, method: str, **plant) -> list:
    """The steps of an investment solve and the dispatch after it."""
    periods = b64({"value_type": "str", "data": ["p2020"]}, "array")
    rows = _plant(load, method, "integer", existing=existing, **{
        "invest_method": "invest_total", "invest_max_total": 300.0, "invest_cost": 1.0, "lifetime_technical": 20.0, "discount_rate": 0.05, **plant})
    extra = [["model", "flexTool", "solves", b64({"value_type": "str", "data": ["build", SOLVE]}, "array")],
             ["solve", "build", "solve_mode", b64("single_solve")], ["solve", "build", "invest_periods", periods],
             ["solve", "build", "realized_invest_periods", periods],
             ["solve", "build", "period_timeset", b64({"index_type": "str", "data": [["p2020", "2day"]]}, "map")]]
    from tests.engine.test_reserve_equal_share import _steps

    entities, values = named_apart("_b", *rows)
    solved, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=[["solve", "build", None], *entities],
                                           values=[*_steps(1), *extra, *values])
    return list(solved.values())


@pytest.mark.parametrize("name, method, existing, load, plant, first, then", [
    # A new plant fails whole in the solve that builds it.
    ("new", ALWAYS, 0.0, 240.0, {}, 240.0, 100.0),
    # Two exist and stay: a full subunit is certain, whatever is built besides.
    ("more", ALWAYS, 2.0, 300.0, {}, 100.0, 100.0),
    # The solve can retire them: whole.
    pytest.param("retire", ALWAYS, 3.0, 240.0, {"invest_method": "retire_no_limit"}, 240.0, 100.0, marks=pytest.mark.release_only),
    # By the units online: no plant, no subunit online; X as soon as one is.
    ("online", ONLINE, 0.0, 240.0, {}, 100.0, 100.0),
    # The capacity built fails with the subunit: 240 − (2 − 1) · 100.
    ("exact", EXACT, 2.0, 240.0, {"invest_min_total": 100.0, "invest_max_total": 100.0}, 140.0, 100.0)])
def test_capacity_of_the_same_solve(tmp_path_factory, name, method, existing, load, plant, first, then) -> None:
    build, dispatch = _build_then_dispatch(tmp_path_factory, f"lfm_build_{name}", load, existing, method, **plant)
    assert _mw(build, "plant_b") == _near(load)
    assert _report(build, "b", "shortfall") == _near(first)
    assert _report(dispatch, "b", "shortfall") == _near(then)


@pytest.mark.parametrize("method", [EXACT, *(pytest.param(method, marks=pytest.mark.release_only) for method in (ALWAYS, ONLINE, SHARE))])
def test_a_plant_that_is_not_built_asks_for_nothing(tmp_path_factory, method) -> None:
    """Building costs more than unserved energy."""
    for step in _build_then_dispatch(tmp_path_factory, f"lfm_not_built_{METHODS.index(method)}", 240.0, 0.0, method, invest_cost=1.0e9):
        assert _mw(step, "plant_b") == _near(0.0)
        assert _report(step, "b", "shortfall") == _near(0.0)
        assert _report(step, "b", "requirement_n_1") == _near(0.0)
