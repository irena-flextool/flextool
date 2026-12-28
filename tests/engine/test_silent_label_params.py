"""Silent-label parameter inputs build the same LP as their unambiguous twin.

A silent-label input is a Map with Toolbox's default index name ``x`` whose keys are periods of other solves only
(``{p2030: ...}`` on the p2020 solve).  The entity then has no value in this solve, so the parameter default
applies.  Each case is paired with a twin that writes the intended value in a form the DB reader resolves
unambiguously; the twins are written by hand from the user meaning, not derived from code output.

Items of specs/github_issues.md:

* 167: a silent-label period Map with no key in the solve resolves to nothing (``pen``).
* 168: one ambiguous silent-label entity drops the whole parameter for its class (``avail``, ``varcost``; the
  unconditional-write field ``self_discharge_loss``, ``sd``, is fixed by the per-entity fallback in
  ``flextool/engine/input/_param_shapes/_resolve.py`` -- ``resolve_param_shape`` now drops only the entity with no key
  in the solve instead of the whole parameter).  ``sd_lab`` and ``sd_const_vs_map`` extend the fix's coverage
  (T168-2).  Keys that are periods of NO solve of the database (``p2050``, ``p_none``; T168-2's former
  ``roll_sd`` / ``roll_const_vs_map`` / ``stoch_eff`` / ``stoch_const_vs_map``) now stop the run with the
  period-key error (``validate_period_keys``): ``test_silent_map_keyed_by_no_period_stops_the_run``.
* 169: the depth-2 annual price ladder (tier -> {price, quantity}) is not read DB-side (``ladder``).

Today the emit seed masks items 167 and 169 (conditional writes), so those pairs hold; the comparison is the
whole LP (every MPS of the chain, canonical up to row/column order) plus the objective.  Item 168's
unconditional-write field (``sd``) was wrong before the per-entity fallback and is now a guard.

Rolling key choice: ``fullYear_roll``'s active solve visits all four of its periods (p2020,
p2025, p2030, p2035) across its rolls, so a silent key of ``p2030`` resolves in the rolls whose window holds
it.  ``roll_p2030_guard`` also checks, at the FlexData level, that sd_probe's resolved value is present only in those
rolls.  The silent values sit on ``sd_probe``, a storage of its own on an isolated node (in the case and
the twin alike).

Each parameter is resolved by itself, so ``avail``, ``varcost`` and ``sd`` stand in one model on ``coal_wind_ev``, where
another unit or storage has the parameter too.  ``pen`` needs a model where no other node has it: it stands beside
``ladder`` on ``coal_ladder_annual``, whose only node with a balance is west.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import polars as pl
import pytest

from tests.db_utils import b64, b64_map, new_db, storage_rows
from tests.engine._lp_rows import lp_snapshot
from tests.engine._unit_db import PLANT_CHAIN, RunCache, utf8

REPO = Path(__file__).resolve().parents[2]
TESTS_JSON = REPO / "tests" / "fixtures" / "tests.json"
STOCH_JSON = REPO / "tests" / "fixtures" / "stochastics.json"
_RTOL_LP = 1e-12
_RTOL_OBJ = 1e-9

# The second storage beside the scenario's own (ev_battery, battery) that carries the silent self_discharge_loss:
# ``sd_probe``, one storage of 1 MWh on an isolated node of its own (no flows, no inflow), in the case and in the
# twin alike, so the twin LPs differ from the case LPs only by what the silent value does.
_PROBE_ENTITIES, _PROBE_VALUES = storage_rows("sd_probe", unit_size_energy=1.0, number_of_existing_storages=1.0)
_PROBE_ENTITIES = [["node", "sd_probe"], *_PROBE_ENTITIES]


def _probe(data: dict, *, name: str, base: str, values: list) -> dict:
    """``_overlay`` with the probe storage ``sd_probe`` added in the override alternative."""
    return lp_snapshot()._overlay(data, name=name, base=base, entities=_PROBE_ENTITIES,
                                   values=[*_PROBE_VALUES, *values])


def _fixture_values(name: str) -> list:
    """The values ``[class, entity, parameter, packed value]`` that the LP fixture *name* writes
    (``tools/lp_snapshot_fixtures``)."""
    data = lp_snapshot().PATCHES[name](json.loads(TESTS_JSON.read_text(encoding="utf-8")))
    rows = [v[:4] for v in data["parameter_values"] if v[4] == name]
    assert rows, name
    return rows


def _and_values(data: dict, name: str, packed: list) -> dict:
    """*data* with the *packed* values in its alternative *name* too."""
    data["parameter_values"] += [[*row, name] for row in packed]
    return data


def _pen_ladder_case(data: dict) -> dict:
    """The depth-2 ladder, and west's penalty_up / penalty_down as a silent map without a key in the solve."""
    return _and_values(lp_snapshot().PATCHES["ladder_ann_depth2"](data), "ladder_ann_depth2", _fixture_values("pen_silent"))


def _pen_ladder_twin(data: dict) -> dict:
    """The depth-3 ladder of coal_ladder_annual, and west penalty_up / penalty_down written as the schema default 10000
    (node penalty_up / penalty_down default_value), which is what a Map with no key in the solve leaves the node with."""
    return lp_snapshot()._overlay(data, name="pen_ladder_twin", base="coal_ladder_annual", values=[
        ["node", "west", "penalty_up", 10000.0], ["node", "west", "penalty_down", 10000.0]])


#: What the silent values of coal_plant leave: only wind_plant has an availability (coal_plant keeps the default) and only
#: (wind_plant, west) an other_operational_cost ((coal_plant, west) keeps no operational cost).
_PLAIN = [["unit", "wind_plant", "availability", 0.5],
          ["unit__outputNode", ["wind_plant", "west"], "other_operational_cost", 3.0]]


def _silent_case(data: dict) -> dict:
    """coal_plant's availability and (coal_plant, west)'s other_operational_cost silent beside wind_plant's constants, and
    sd_probe self_discharge_loss = {p2030: 0.1} with index ``x``: no key in the p2020 solve, so these values must change
    nothing, and ev_battery keeps its own self_discharge_loss, the constant 0.001.  A constant has no index column, so
    sd_probe's lone unmatched key leaves the whole-frame value-domain probe ambiguous and only the per-entity fallback
    saves ev_battery's own value."""
    lps = lp_snapshot()
    return _and_values(_probe(data, name="silent", base="coal_wind_ev", values=[
        ["storage", "sd_probe", "self_discharge_loss", lps._pmap({"p2030": 0.1}, index_name="x")]]),
        "silent", [*_fixture_values("avail_silent"), *_fixture_values("varcost_silent")])


def _no_value_twin(data: dict) -> dict:
    """The probe storage without a value of its own: what a map with no key in the solve leaves."""
    return _probe(data, name="no_value_twin", base="coal_wind_ev", values=_PLAIN)


def _labelled_twin(data: dict) -> dict:
    """The silent case against its LABELLED twin (not just "no override at all"): the same sd_probe
    self_discharge_loss = {p2030: 0.1}, but ``index_name="period"`` (unambiguous): the reader classifies it as MAP_PERIOD
    directly and sd_probe's row is filtered out by the solve's own periods (p2030 is not p2020).  Before the fix: silent
    and labelled diverge, because the silent form drops ev_battery's own loss too."""
    lps = lp_snapshot()
    return _probe(data, name="labelled_twin", base="coal_wind_ev", values=[
        *_PLAIN, ["storage", "sd_probe", "self_discharge_loss", lps._pmap({"p2030": 0.1}, index_name="period")]])


def _own_map_twin(data: dict) -> dict:
    """ev_battery's own loss, a constant in the case, as a silent map keyed by the solve's own active period (p2020), beside
    sd_probe's silent map without a key in the solve: the whole-frame probe resolves this directly (p2020 is a genuine
    period), independently of the fix, so this twin is the reference value of the constant."""
    lps = lp_snapshot()
    return _probe(data, name="own_map_twin", base="coal_wind_ev", values=[
        *_PLAIN, ["storage", "ev_battery", "self_discharge_loss", lps._pmap({"p2020": 0.001}, index_name="x")],
        ["storage", "sd_probe", "self_discharge_loss", lps._pmap({"p2030": 0.1}, index_name="x")]])


# ---------------------------------------------------------------------------
# keys that are periods nowhere in the database: the period-key error (supersedes T168-2's roll_sd,
# roll_const_vs_map, stoch_eff and stoch_const_vs_map, which read them as "no value in this solve")
# ---------------------------------------------------------------------------


def _roll_p2050_case(data: dict) -> dict:
    """battery self_discharge_loss as the constant 0.001, plus sd_probe's silent map keyed by p2050 on fullYear_roll:
    p2050 is a period of no solve of tests.json (nor in a periods_available) and no time step."""
    lps = lp_snapshot()
    return _probe(data, name="roll_p2050", base="fullYear_roll", values=[
        ["storage", "battery", "self_discharge_loss", 0.001],
        ["storage", "sd_probe", "self_discharge_loss", lps._pmap({"p2050": 0.1}, index_name="x")]])


def _stoch_p_none_case(data: dict) -> dict:
    """coal_plant.efficiency = {p_none: 0.5} with index ``x`` on 2_day_stochastic_dispatch: p_none is a period of
    no solve of stochastics.json and no time step."""
    lps = lp_snapshot()
    return lps._overlay(data, name="stoch_p_none", base="2_day_stochastic_dispatch", values=[
        ["unit", "coal_plant", "efficiency", lps._pmap({"p_none": 0.5}, index_name="x")]])


#: (case patch, scenario, json path, the error line of the entity, its suggestion or None).  The roll and the
#: stochastic solve: the check runs once per run, before any solve, whatever the solve kind.
PERIOD_KEY_CASES = [
    pytest.param(_roll_p2050_case, "roll_p2050", TESTS_JSON,
                 "storage 'sd_probe', parameter 'self_discharge_loss' (alternative 'roll_p2050'): map key 'p2050' is "
                 "not "
                 "a period.", " Did you mean ", id="roll_p2050"),
    pytest.param(_stoch_p_none_case, "stoch_p_none", STOCH_JSON,
                 "unit 'coal_plant', parameter 'efficiency' (alternative 'stoch_p_none'): map key 'p_none' is not a "
                 "period.", None, id="stoch_p_none"),
]


@pytest.mark.parametrize("patch, scenario, json_path, line, hint", PERIOD_KEY_CASES)
def test_silent_map_keyed_by_no_period_stops_the_run(tmp_path_factory, patch, scenario, json_path, line,
                                                     hint) -> None:
    """A silent (``x``) map whose keys are neither periods of any solve of the database nor time steps, and do not
    look like time steps, is a period map with a mistyped key: the period-key error (header, the entity line, the
    model.periods_available hint), not the time-series error ("no key on a timeline")."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.input._solve_state import FlexToolConfigError

    work = tmp_path_factory.mktemp(scenario)
    url = new_db(work / "f.sqlite", patch(json.loads(json_path.read_text())))
    with pytest.raises(FlexToolConfigError) as err:
        run_chain_from_db(url, scenario, work_folder=work / "w", warm=False)
    msg = str(err.value)
    assert "Map keys that are not periods of any solve in the database:\n  " + line in msg, msg
    assert msg.count("parameter '") == 1, msg  # one value, one line (a storage's value is named once, as the storage)
    assert "\nIf a key is a period of data you keep for other models, add it to model.periods_available." in msg
    assert "time step of a timeline" not in msg, msg
    if hint is not None:
        assert line + hint in msg, msg


# ---------------------------------------------------------------------------
# T168-2 guard: roll_p2030_guard -- the explicit per-roll presence guard
# ---------------------------------------------------------------------------


#: fullYear_roll with an 84 h horizon and a 72 h jump: a roll for each of its four 72-h periods that looks 12 h into the
#: next one (of its own, 8 h every 4 h, 72 rolls).
_LONG_ROLLS = [["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 84.0],
               ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 72.0]]


def _roll_p2030_guard_case(data: dict) -> dict:
    """sd_probe self_discharge_loss = {p2030: 0.1} with index ``x`` (silent) on fullYear_roll.  p2030 IS one of
    fullYear_roll's periods, so (unlike roll_sd/roll_const_vs_map) this does not reach the per-entity
    fallback: the whole-frame probe already resolves it via the union of keys.  Passes before and after; it
    guards that the per-roll resolution gives sd_probe's value in exactly the rolls whose window holds p2030."""
    lps = lp_snapshot()
    return _probe(data, name="roll_p2030_guard", base="fullYear_roll", values=[
        *_LONG_ROLLS, ["storage", "sd_probe", "self_discharge_loss", lps._pmap({"p2030": 0.1}, index_name="x")]])


def _roll_p2030_guard_twin(data: dict) -> dict:
    """Same map, labelled (``index_name="period"``): unambiguous in every roll, so this is the reference LP
    for ``_roll_p2030_guard_case``."""
    lps = lp_snapshot()
    return _probe(data, name="roll_p2030_guard_twin", base="fullYear_roll", values=[
        *_LONG_ROLLS, ["storage", "sd_probe", "self_discharge_loss", lps._pmap({"p2030": 0.1}, index_name="period")]])


#: Case and twin: (patch, scenario).
CASES = {"pen_ladder": (_pen_ladder_case, "ladder_ann_depth2"), "silent": (_silent_case, "silent"),
         "roll": (_roll_p2030_guard_case, "roll_p2030_guard")}
TWINS = [pytest.param("pen_ladder", _pen_ladder_twin, "pen_ladder_twin", id="penalty-and-ladder"),
         pytest.param("silent", _no_value_twin, "no_value_twin", id="no-value"),
         pytest.param("silent", _labelled_twin, "labelled_twin", id="labelled"),
         pytest.param("silent", _own_map_twin, "own_map_twin", id="constant-and-map"),
         pytest.param("roll", _roll_p2030_guard_twin, "roll_p2030_guard_twin", id="roll_p2030_guard")]


def _build_and_run(tmp_path_factory, patch, scenario: str,
                   json_path: Path = TESTS_JSON) -> tuple[list[tuple[str, Path, float]], list[float]]:
    """:func:`_built_and_steps` with each step's objective in place of the steps."""
    built, steps = _built_and_steps(tmp_path_factory, patch, scenario, json_path)
    return built, [float(s.solution.obj) for s in steps.values()]


def _built_and_steps(tmp_path_factory, patch, scenario: str,
                     json_path: Path = TESTS_JSON) -> tuple[list[tuple[str, Path, float]], dict]:
    """Build the DB from ``json_path`` + ``patch``, run the chain cold, and return every built Problem as
    (solve, MPS path, objective offset) in build order plus the steps."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.model import core

    lps = lp_snapshot()
    work = tmp_path_factory.mktemp(scenario)
    url = new_db(work / "f.sqlite", patch(json.loads(json_path.read_text(encoding="utf-8"))))

    built: list[tuple[str, Path, float]] = []
    original = core.build_flextool

    def capturing(m, d, *args, **kwargs):
        result = original(m, d, *args, **kwargs)
        solve = lps._solve_name_from_stack()
        path = work / f"{len(built):03d}_{lps._safe(solve)}.mps"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the objective offset is kept separately
            m.write_mps(path, emit_names=True)
        built.append((solve, path, float(m._obj_offset)))
        return result

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(core, "build_flextool", capturing)
        # keep_solutions=True: a rolling solve only keeps its LAST roll's solution otherwise, and every
        # step's objective is asserted below.
        steps = run_chain_from_db(url, scenario, work_folder=work / "w", warm=False, keep_solutions=True)
    assert built, f"{scenario}: no Problem was built"
    assert steps and all(s.solution is not None and s.solution.optimal for s in steps.values())
    return built, steps


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """``cases(name)``: the LPs and the steps of that case, solved once."""
    done = {}

    def get(name: str):
        if name not in done:
            done[name] = _built_and_steps(tmp_path_factory, *CASES[name])
        return done[name]
    return get


@pytest.mark.parametrize("case, twin_patch, twin_scenario", TWINS)
def test_silent_label_case_builds_the_twin_lp(tmp_path_factory, cases, case, twin_patch, twin_scenario):
    lps = lp_snapshot()
    case_lp, case_steps = cases(case)
    twin_lp, twin_obj = _build_and_run(tmp_path_factory, twin_patch, twin_scenario)

    assert len(case_lp) == (4 if case == "roll" else 1)
    assert [s for s, _, _ in case_lp] == [s for s, _, _ in twin_lp]
    diffs = {}
    for (solve, pa, off_a), (_, pb, off_b) in zip(case_lp, twin_lp):
        msgs = lps.canonical_diff(lps.parse_mps(pa), lps.parse_mps(pb), _RTOL_LP, off_a, off_b)
        if msgs:
            diffs[solve] = msgs
    assert not diffs, f"case LP differs from its twin: {diffs}"
    assert [float(s.solution.obj) for s in case_steps.values()] == pytest.approx(twin_obj, rel=_RTOL_OBJ)


# ---------------------------------------------------------------------------
# roll_p2030_guard's FlexData-level presence check
# ---------------------------------------------------------------------------


def test_roll_p2030_present_only_in_the_rolls_holding_it(cases):
    """sd_probe's self_discharge_loss (keyed by p2030, silent) resolves to a value only in the rolls whose window
    holds p2030, and to nothing in every other roll -- the per-roll re-evaluation must
    see a different drop set per roll, not a single answer memoised for the whole solve.  Of the four rolls the
    second (p2025, and 12 h of p2030) and the third (p2030, and 12 h of p2035) hold it."""
    _, steps = cases("roll")

    with_p2030, without_p2030 = [], []
    for solve, step in steps.items():
        dt = step.flex_data.dt
        dt_df = dt.collect() if hasattr(dt, "collect") else dt
        holds_p2030 = "p2030" in dt_df["d"].cast(pl.Utf8).to_list()
        loss = step.flex_data.p_state_self_discharge
        loss_df = loss.frame if loss is not None else pl.DataFrame(schema={"n": pl.Utf8})
        loss_df = loss_df.collect() if hasattr(loss_df, "collect") else loss_df
        probe_present = loss_df.filter(pl.col("n").cast(pl.Utf8) == "sd_probe").height > 0
        (with_p2030 if holds_p2030 else without_p2030).append(probe_present)

    assert (len(with_p2030), len(without_p2030)) == (2, 2), "the rolls of fullYear_roll changed"
    assert all(with_p2030), f"sd_probe should be present in every roll holding p2030: {with_p2030}"
    assert not any(without_p2030), f"sd_probe should be absent from every roll NOT holding p2030: {without_p2030}"


# ---------------------------------------------------------------------------
# An unnamed map beside named maps: each unit and commodity has its own values, single and rolling
# ---------------------------------------------------------------------------

_RUNS = RunCache()
SOLVE_2DAY = "y2020_2day_dispatch"
T48 = [f"t{i:04d}" for i in range(1, 49)]
#: 0.40, 0.41, ... 0.46, repeating.  60 MWh per step at these efficiencies burn 60 / E: 6721.622 MWh in 48 steps.
EFF = {t: round(0.40 + 0.01 * (i % 7), 2) for i, t in enumerate(T48)}
#: 20, 21, ... 26, repeating: 1101 in 48 steps.
PRICE = {t: 20.0 + i % 7 for i, t in enumerate(T48)}
_ROLLS = [["solve", SOLVE_2DAY, "solve_mode", b64("rolling_window")],
          ["solve", SOLVE_2DAY, "rolling_solve_horizon", b64(24.0)],
          ["solve", SOLVE_2DAY, "rolling_solve_jump", b64(24.0)]]


def _mixed_run(tmp_path_factory, *, order: str, rolling: bool, name: str | None) -> dict:
    """Units a-d on nodes of their own (inflow -60 per step), each fed by a commodity.  ``efficiency``: a has EFF unnamed
    (*name* None; ``time`` for the twin), b {p2020: 0.6} named ``period``, c and d EFF named ``time``; d has
    ``min_load_efficiency`` (min_load 0.5, efficiency there 0.25).  ``price``: a {p2020: 30} named, b PRICE unnamed, c
    and d 20.  *order* of the rows, so of the values in the database: as listed or reversed."""
    eff = {"a": b64_map(EFF, name), "b": b64_map({"p2020": 0.6}), "c": b64_map(EFF, "time"), "d": b64_map(EFF, "time")}
    price = {"a": b64_map({"p2020": 30.0}), "b": b64_map(PRICE, name), "c": b64(20.0), "d": b64(20.0)}
    entities, links, values = [], [], []
    for x in eff:
        unit, node, fuel, com = f"unit_{x}", f"node_{x}", f"fuel_{x}", f"com_{x}"
        entities += [["node", node, None], ["node", fuel, None], ["unit", unit, None], ["commodity", com, None]]
        links += [["unit__inputNode", [unit, fuel], None], ["unit__outputNode", [unit, node], None],
                  ["commodity__node", [com, fuel], None]]
        values += [["node", node, "node_type", b64("balance")], ["node", node, "inflow", b64(-60.0)],
                   ["node", fuel, "node_type", b64("commodity")], ["commodity", com, "price", price[x]],
                   ["unit", unit, "existing", b64(100.0)], ["unit", unit, "efficiency", eff[x]]]
    values += [["unit", "unit_d", "conversion_method", b64("min_load_efficiency")],
               ["unit", "unit_d", "startup_method", b64("linear")], ["unit", "unit_d", "min_load", b64(0.5)],
               ["unit", "unit_d", "efficiency_at_min_load", b64(0.25)]]
    if order == "reversed":
        entities, links, values = entities[::-1], links[::-1], values[::-1]
    steps, _folder, _scenario = _RUNS.get(
        tmp_path_factory, alt="mixed_maps", base_chain=PLANT_CHAIN, entities=entities + links,
        values=values + (_ROLLS if rolling else []))
    return steps


def _by_step(param, entity: str, dt: pl.DataFrame) -> dict:
    """``{step: value}`` of *entity* (the first dimension) over the solve's ``dt``; one value per step."""
    frame = utf8(param.frame)
    dt = utf8(dt).select("d", "t")
    on = [c for c in ("d", "t") if c in frame.columns]
    frame = frame.join(dt, on=on) if on else frame.join(dt, how="cross")
    rows = frame.filter(pl.col(frame.columns[0]) == entity).select("t", "value").rows()
    assert len(dict(rows)) == len(rows), f"{entity}: several values in one step"
    return dict(rows)


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
@pytest.mark.parametrize("order", ["as_listed", "reversed"])
def test_unnamed_map_beside_named_maps_keeps_every_value(tmp_path_factory, order, rolling):
    """Before, in a single solve: as listed, unit_c had 0.40 in every step and com_b no price; reversed, unit_a had an
    efficiency of 1.  In rolls, as listed, com_b had no price and unit_d a wrong part-load curve."""
    steps = _mixed_run(tmp_path_factory, order=order, rolling=rolling, name=None)
    assert len(steps) == (2 if rolling else 1)
    slopes: dict = {u: {} for u in "abcd"}
    sections: dict = {}
    prices: dict = {c: {} for c in "abcd"}
    for step in steps.values():
        fd = step.flex_data
        for x in "abcd":
            slopes[x] |= _by_step(fd.p_slope, f"unit_{x}", fd.dt)
            prices[x] |= _by_step(fd.p_commodity_price, f"com_{x}", fd.dt)
        sections |= _by_step(fd.p_section, "unit_d", fd.dt)
    want = {t: 1 / e for t, e in EFF.items()}
    assert slopes["a"] == pytest.approx(want)
    assert slopes["b"] == pytest.approx(dict.fromkeys(T48, 1 / 0.6))
    assert slopes["c"] == pytest.approx(want)
    # The line through (0.5, 0.5 / 0.25) and (1, 1 / E), in fuel per unit of capacity: slope 2 (1/E - 2), section 4 - 1/E.
    assert slopes["d"] == pytest.approx({t: 2 * (1 / e - 2) for t, e in EFF.items()})
    assert sections == pytest.approx({t: 4 - 1 / e for t, e in EFF.items()})
    assert prices["a"] == dict.fromkeys(T48, 30.0)
    assert prices["b"] == PRICE
    # 60 MWh per step: a and c burn 6721.622 MWh in the two days.
    assert sum(60 * v for v in slopes["c"].values()) == pytest.approx(6721.622, abs=1e-3)

    twin = _mixed_run(tmp_path_factory, order=order, rolling=rolling, name="time")
    assert [s.solution.obj for s in steps.values()] == pytest.approx([s.solution.obj for s in twin.values()], rel=1e-9)


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
def test_fuel_per_output_of_an_unnamed_time_map_beside_a_period_and_a_time_map(tmp_path_factory, rolling):
    """Fuel per output is 1 / efficiency, in a single solve and in the rolls, which read it from the database too: a (unnamed)
    and c (named ``time``) 1 / 0.40, 1 / 0.41, ... 1 / 0.46 and again from the eighth step, b 1 / 0.60.  The second roll
    starts at t0025, the fourth value of the row.  Before: c had 1 / 0.40 in every step."""
    seven = [2.5, 2.4390244, 2.3809524, 2.3255814, 2.2727273, 2.2222222, 2.1739130]
    steps = list(_mixed_run(tmp_path_factory, order="as_listed", rolling=rolling, name=None).values())
    starts = [0, 24] if rolling else [0]
    assert len(steps) == len(starts)
    for step, start in zip(steps, starts):
        fd = step.flex_data
        slope = {u: _by_step(fd.p_slope, f"unit_{u}", fd.dt) for u in "abc"}
        ts = T48[start:start + 24] if rolling else T48
        want = {t: seven[(start + i) % 7] for i, t in enumerate(ts)}
        assert slope["a"] == pytest.approx(want, abs=1e-6)
        assert slope["c"] == pytest.approx(want, abs=1e-6)
        assert slope["b"] == pytest.approx(dict.fromkeys(ts, 1.6666667), abs=1e-6)


def test_empty_maps_leave_the_values_of_the_other_entities(tmp_path_factory):
    """Commodity c's price is an empty map without a name, unit c's efficiency one named ``period`` and its availability
    one named ``time``: no values.  The prices of a and b stay 20, their efficiencies 0.5, and the run equals the one
    without c's three values.  Before: no commodity had a price, or the run stopped with a polars error."""
    def model(empties: bool) -> dict:
        entities, links, values = [], [], []
        for x in "abc":
            unit, node, fuel, com = f"unit_{x}", f"node_{x}", f"fuel_{x}", f"com_{x}"
            entities += [["node", node, None], ["node", fuel, None], ["unit", unit, None], ["commodity", com, None]]
            links += [["unit__inputNode", [unit, fuel], None], ["unit__outputNode", [unit, node], None],
                      ["commodity__node", [com, fuel], None]]
            values += [["node", node, "node_type", b64("balance")], ["node", node, "inflow", b64(-60.0)],
                       ["node", fuel, "node_type", b64("commodity")], ["unit", unit, "existing", b64(100.0)]]
            if x != "c":
                values += [["commodity", com, "price", b64(20.0)], ["unit", unit, "efficiency", b64(0.5)]]
        if empties:
            values += [["commodity", "com_c", "price", b64_map({}, None)], ["unit", "unit_c", "efficiency", b64_map({})],
                       ["unit", "unit_c", "availability", b64_map({}, "time")]]
        steps, _folder, _scenario = _RUNS.get(tmp_path_factory, alt="empty_maps", base_chain=PLANT_CHAIN,
                                              entities=entities + links, values=values)
        return steps

    (step,), (twin,) = model(True).values(), model(False).values()
    fd = step.flex_data
    for x in "ab":
        assert _by_step(fd.p_commodity_price, f"com_{x}", fd.dt) == dict.fromkeys(T48, 20.0)
        assert _by_step(fd.p_slope, f"unit_{x}", fd.dt) == dict.fromkeys(T48, 2.0)
    assert _by_step(fd.p_commodity_price, "com_c", fd.dt) == {}
    assert step.solution.obj == pytest.approx(twin.solution.obj, rel=1e-9)
