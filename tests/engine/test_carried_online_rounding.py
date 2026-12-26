"""The units online, start-ups and shut-downs a solve hands to the next one are free of solver noise.  Every
continuous column within the solve's noise floor is exactly 0 and every integer column within the integrality
tolerance a whole number from the moment the solution is read (``output._solution_noise.snap_solution``).  Where
the handoff is produced (``flex_data.build_handoff_from_solution``) an integer column is rounded to the nearest
integer and the start-ups and shut-downs of a unit with integer units online go to whole units together, so their
difference stays the change of the units online.  A unit whose carried units online went to 0 also carries its
ramp flow as 0.  An override of these carriers is set to 0 near 0 too.  Solver noise that depends on the platform
or the thread count then no longer reaches the next LP's near-zero and whole-unit values: the fixed units online
of a market stage (``p_fix_online``), the carried units online (``p_roll_continue_online``), the carried minimum up / down time
(``uptime_carry`` / ``downtime_carry``) and the carried ramp flow (``p_roll_continue_flow``).

Acceptance 1 checks the rules on hand values.  Acceptance 2 runs ``rolling_separate_dispatch.json`` (the two-stage
case of ``tests.engine.test_realization_inherits``, with a loose ramp limit on both units so that a ramp flow is
carried) twice, once with noise added to the solution before it is read, and compares the two runs.  The noise:
±3e-8 on every value of an integer column, and also on the start-ups / shut-downs of units with integer units
online (real start-ups of 1 or 2 units included); ±0.3 × the column's noise floor (``tol_p · 2^−ubs / cf``) on the
values of a continuous column (units online, start-ups, shut-downs, the two units' flows) that are exactly 0.  A
nonzero continuous value gets no noise: it is carried as it is, so noise there would change the next LP whatever
the rounding.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from flextool.engine.output._coarse_flows import var_is_integer
from flextool.engine.preprocess.flex_data import round_whole_unit_events, snap_carried_online
from tests.db_utils import b64
from tests.engine._unit_db import utf8
from tests.engine.online.test_online_free_first_step import ROLLS, _reporter, _run_rolling

UNITS = ("coal_plant", "gas_plant")


def test_integer_columns_round_to_the_nearest_integer() -> None:
    frame = pl.DataFrame({"p": list("abcde"), "value": [1.9999999, 2.0000004, 0.0000003, -0.0000002, 3.0]})
    out = snap_carried_online(frame, True, 1e-7)
    assert out["value"].to_list() == [2.0, 2.0, 0.0, 0.0, 3.0]
    assert out["p"].to_list() == list("abcde")


def test_continuous_columns_within_the_tolerance_become_zero() -> None:
    """Only ``|v| ≤ zero`` moves; 2e-7 is above a 1e-7 tolerance and is kept as it is."""
    frame = pl.DataFrame({"p": list("abcdef"), "value": [3e-10, -4e-9, 1e-7, 2e-7, 0.4, 0.4000003]})
    out = snap_carried_online(frame, False, 1e-7)
    assert out["value"].to_list() == [0.0, 0.0, 0.0, 2e-7, 0.4, 0.4000003]


def test_several_value_columns_are_snapped() -> None:
    frame = pl.DataFrame({"p": ["a", "b"], "startup": [2e-9, 1.0], "shutdown": [0.5, -1e-8]})
    out = snap_carried_online(frame, False, 1e-7, columns=("startup", "shutdown"))
    assert out.rows() == [("a", 0.0, 0.5), ("b", 1.0, 0.0)]


def test_whole_unit_events_keep_the_change_of_units_online() -> None:
    """su − sd is the integer change of units online Δ (+ noise).  Hand values: (1.5, 0.5), Δ = 1 → (2, 1) (rounding
    each half-to-even would give (2, 0), Δ = 2); (1 + 3e-8, 0) → (1, 0); (2e-8, 1 − 1e-8), Δ = −1 → (0, 1);
    (0.5, 0.5), Δ = 0 → (1, 1); (3e-8, −2e-8) → (0, 0)."""
    frame = pl.DataFrame({"p": list("abcde"), "startup": [1.5, 1 + 3e-8, 2e-8, 0.5, 3e-8],
                          "shutdown": [0.5, 0.0, 1 - 1e-8, 0.5, -2e-8]})
    out = round_whole_unit_events(frame)
    assert list(zip(out["startup"], out["shutdown"])) == [(2.0, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0),
                                                           (0.0, 0.0)]


def test_an_override_of_carried_units_online_is_snapped_near_zero() -> None:
    """Overrides of ``roll_end_online`` / ``online_history`` come from no LP: HiGHS' default 1e-7 is the "near"."""
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import translate_overrides_to_provider

    class _Provider:
        def __init__(self) -> None:
            self.got: dict = {}

        def put(self, key, frame, source=None) -> None:
            self.got[key] = frame

    prov = _Provider()
    translate_overrides_to_provider({
        K.HANDOFF_ROLL_END_ONLINE: pl.DataFrame({"process": ["a", "b"], "value": [5e-8, 0.3]}),
        K.HANDOFF_ONLINE_HISTORY: pl.DataFrame({"process": ["a"], "period": ["p"], "step": ["t1"],
                                                "startup": [1e-9], "shutdown": [1.0], "duration": [1.0],
                                                "hours_to_end": [1.0]}),
    }, prov)
    assert prov.got[K.OVERRIDE_ROLL_END_ONLINE]["value"].to_list() == [0.0, 0.3]
    hist = prov.got[K.OVERRIDE_ONLINE_HISTORY]
    assert hist["startup"].to_list() == [0.0] and hist["shutdown"].to_list() == [1.0]


_ONLINE = ("v_online_linear", "v_online_integer")
_EVENTS = ("v_startup_linear", "v_startup_integer", "v_shutdown_linear", "v_shutdown_integer")


def _add_noise(sol, problem) -> None:
    """The noise of the module docstring, on ``sol.col_value`` before the solution is snapped."""
    from flextool.engine.output._solution_noise import solve_method

    _, _, tol, ubs, _ = solve_method(sol, problem)
    x = np.array(sol.col_value, dtype=float)
    factors = getattr(sol, "layer2_col_factors", None)
    cf = np.ones(x.shape[0]) if factors is None else np.asarray(factors, dtype=float)
    integer_online = var_is_integer(sol, "v_online_integer")
    for name in (*_ONLINE, *_EVENTS, "v_flow"):
        var = sol._vars.get(name)
        if var is None or var.frame.height == 0:
            continue
        frame = var.frame
        if name == "v_flow":
            frame = frame.filter(pl.col(frame.columns[0]).cast(pl.Utf8).is_in(list(UNITS)))
        ids = frame["col_id"].to_numpy()
        sign = np.where(np.arange(ids.shape[0]) % 2 == 0, 1.0, -1.0)
        if var.integer or (name in _EVENTS and name.endswith("_integer") and integer_online):
            x[ids] += 3e-8 * sign
        else:
            at_zero = x[ids] == 0.0
            x[ids] += np.where(at_zero, 0.3 * tol * 2.0 ** (-ubs) / cf[ids] * sign, 0.0)
    sol.col_value = x


def _with_ramp(startup: str):
    """The reported case (``_reporter``) with a ramp limit of 1/min on both units' output (never binding with 1-h
    steps), so that each roll carries its last flow to the next, and min up / down times of 23 h (10 h in the
    reported case), so that the carried on-line history spans nearly the whole 24-h jump and holds whole-unit
    start-ups and shut-downs."""
    base = _reporter(startup)

    def patch(data: dict) -> dict:
        data = base(data)
        for r in data["parameter_values"]:
            if r[0] == "unit" and r[2] in ("min_uptime", "min_downtime"):
                r[3] = b64(23.0, "float")
        for unit in UNITS:
            arc = [unit, "demand_node"]
            data["parameter_values"] += [
                ["unit__outputNode", arc, "ramp_method", b64("ramp_limit", "str"), "system"],
                ["unit__outputNode", arc, "ramp_speed_up", b64(1.0, "float"), "system"],
                ["unit__outputNode", arc, "ramp_speed_down", b64(1.0, "float"), "system"]]
        return data
    return patch


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """``{(startup_method, noise): steps}``, each run once (strict autoscale, as the other two-stage tests)."""
    from flextool.engine.output import _solution_noise

    cache: dict = {}

    def get(startup: str, noise: bool):
        key = (startup, noise)
        if key not in cache:
            mp = pytest.MonkeyPatch()
            mp.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
            if noise:
                snap = _solution_noise.snap_solution

                def noisy_snap(sol, problem, **kw):
                    _add_noise(sol, problem)
                    return snap(sol, problem, **kw)
                mp.setattr(_solution_noise, "snap_solution", noisy_snap)
            try:
                cache[key] = _run_rolling(tmp_path_factory.mktemp(f"pin_{startup}_{noise}"), _with_ramp(startup))
            finally:
                mp.undo()
        return cache[key]
    return get


def _frame(step, field: str) -> "pl.DataFrame | None":
    value = getattr(step.flex_data, field, None)
    if value is None:
        return None
    frame = value.frame if hasattr(value, "frame") else value
    keys = [c for c in frame.columns if c != "value"]
    return utf8(frame).sort(keys)


@pytest.mark.solver
@pytest.mark.parametrize("startup", ["integer", pytest.param("linear", marks=pytest.mark.nightly_heavy)])
def test_carried_units_online_are_the_same_with_solver_noise(runs, startup) -> None:
    """Every roll's fixed units online, carried units online, carried minimum up / down time and carried ramp flow
    are the same with and without the noise, exactly.  The fixes: both units (the group ``fix_in_uc``) at the 24
    steps of each realization roll's jump (as in ``test_realization_inherits``), whole units for ``integer``.  Each
    roll after the first pair carries units online, an on-line history (with ``integer`` whole-unit start-ups and
    shut-downs, which got noise) and a ramp flow; a carried ramp flow of a unit carried offline is 0."""
    clean, noisy = runs(startup, False), runs(startup, True)
    assert list(clean) == ROLLS and list(noisy) == ROLLS
    seen = {"p_fix_online": 0, "p_roll_continue_online": 0, "online_startup_history": 0, "p_roll_continue_flow": 0}
    started = stopped = 0.0
    for roll in ROLLS:
        for field in (*seen, "uptime_carry", "downtime_carry"):
            a, b = _frame(clean[roll], field), _frame(noisy[roll], field)
            assert (a is None) == (b is None), (roll, field)
            if a is None:
                continue
            assert a.equals(b), (roll, field)
            seen[field] = seen.get(field, 0) + 1
            if field == "online_startup_history":
                started = max(started, float(a["startup"].max()))
                stopped = max(stopped, float(a["shutdown"].max()))
            if field == "p_fix_online":
                assert a.height == 48, roll
                if startup == "integer":
                    assert all(float(v).is_integer() for v in a["value"]), roll
        online, flow = _frame(noisy[roll], "p_roll_continue_online"), _frame(noisy[roll], "p_roll_continue_flow")
        if online is not None and flow is not None:
            off = set(online.filter(pl.col("value") == 0.0)["p"])
            assert all(v == 0.0 for p, v in zip(flow["p"], flow["value"]) if p in off), roll
    assert seen["p_fix_online"] == len(ROLLS) // 2
    assert seen["p_roll_continue_online"] == seen["p_roll_continue_flow"] == len(ROLLS) - 2
    assert seen["online_startup_history"] == len(ROLLS) - 2
    if startup == "integer":
        assert started >= 1.0 and stopped >= 1.0


def _without_gas(data: dict) -> dict:
    """The reported case (``_reporter("linear")``) with ``gas_plant.existing`` 0: a unit without capacity, whose
    units online ``flow ≤ capacity`` and ``online ≤ existing / unitsize`` hold at 0."""
    data = _reporter("linear")(data)
    for r in data["parameter_values"]:
        if r[0] == "unit" and r[1] == "gas_plant" and r[2] == "existing":
            r[3] = b64(0.0, "float")
    return data


@pytest.mark.solver
def test_a_unit_without_capacity_carries_no_units_online(tmp_path_factory, monkeypatch) -> None:
    """``gas_plant`` has no capacity (existing 0, no investment), so its units online are 0 in every roll.  The
    noise an interior-point solution without crossover can leave on such a column (dual-degenerate: no reduced cost
    marks it at its bound, and it can sit far above 100 × the floor) is put on every ``v_online_linear`` value of
    gas_plant after the solution is snapped: 0.3 units, which neither the snap nor the handoff's rounding (0 only
    within the floor) removes.  The zero-capacity rule applied where the solution is read sets them to 0, so every
    roll after the first pair carries ``p_roll_continue_online`` = 0 for gas_plant (before, 0.3 was carried), and
    the solution of every roll — what the results report — holds 0 too."""
    from flextool.engine.output import _solution_noise

    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
    snap = _solution_noise.snap_solution
    injected: list[int] = []

    def noisy_snap(sol, problem, **kw):
        floors = snap(sol, problem, **kw)
        var = sol._vars.get("v_online_linear")
        if var is not None and var.frame.height > 0:
            ids = var.frame.filter(pl.col("p").cast(pl.Utf8) == "gas_plant")["col_id"].to_numpy()
            x = np.array(sol.col_value, dtype=float)
            x[ids] = 0.3
            sol.col_value = x
            injected.append(int(ids.shape[0]))
        return floors
    monkeypatch.setattr(_solution_noise, "snap_solution", noisy_snap)
    steps = _run_rolling(tmp_path_factory.mktemp("gas_without_capacity"), _without_gas)
    assert list(steps) == ROLLS and injected and min(injected) > 0
    carried = 0
    for roll in ROLLS:
        online = utf8(steps[roll].solution.value("v_online_linear")).filter(pl.col("p") == "gas_plant")
        assert online.height > 0 and (online["value"] == 0.0).all(), roll
        frame = _frame(steps[roll], "p_roll_continue_online")
        if frame is not None:
            gas = frame.filter(pl.col("p") == "gas_plant")
            assert gas["value"].to_list() == [0.0], roll
            carried += 1
    assert carried == len(ROLLS) - 2
