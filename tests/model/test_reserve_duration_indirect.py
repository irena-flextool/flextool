"""reserve_duration: an indirect unit drawing on a storage node holds the energy to sustain its reserve.

reserves.md (storage-backed reserve energy adequacy): when a provider draws on a storage node, its upward reserve
needs ``reservation_MW × reserve_duration / η`` of stored energy.  The rows used to take the other end of the
reserve arc as the storage node, which for an indirect unit (several inputs or outputs) is the unit itself, so an
indirect unit on an empty store committed its full reserve.

Vehicle: ``tests/fixtures/tests.json`` plus one override alternative.  Node ``fuel_store``: a balance node with no
inflow and a ``node_is_the_storage`` storage of 20 MWh (unit_size_energy 1 × 20 existing).  A 100 MW unit with
efficiency 0.9 draws on it: ``gen_s`` (direct: one output, west) or ``chp_s`` (indirect: outputs west and heat).
Upward reserve ``rs`` of group ``electricity`` (west), reservation 50 MW, penalty 1000, ``reserve_duration`` 2 h.

Hand derivation (EQ reserve_storage_up_floor):  v_state·1 ≥ v_reserve·100·2/0.9 and v_state ≤ 20
⇒ v_reserve ≤ 20·0.9/200 = 0.09 units = 9 MW.  Holding the store full and committing 9 MW is optimal (each reserve MW
saves 1000 CUR of shortfall penalty), the same for both units.  Before the fix ``chp_s`` committed 50 MW from an
empty store.

Single solve, rolling (2-day dispatch rolled 24 h / 12 h) and nested (the synthetic investment sub-solves
``invest_5weeks_<p>``): the row exists for the indirect unit and holds at every step.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.db_utils import storage_rows
from tests.engine._unit_db import RunCache, b64, b64_auto, build, cstr_over, utf8

pytestmark = pytest.mark.solver

SINGLE_CHAIN = ["init", "west", "coal", "heat"]
NESTED_CHAIN = ["init", "west", "coal", "coal_invest", "wind", "battery", "heat", "5weeks",
                "invest_solveSequence_5weeks", "invest_allYears_5weeks", "invest_oneYear4Times_5weeks",
                "invest_twoYears4Times_5weeks"]
NESTED_PERIODS = ["p2020", "p2025", "p2030", "p2035"]
SOLVE = "y2020_2day_dispatch"
UNITSIZE = 100.0       # existing 100 MW, no unit_size: the existing capacity
STATE_UNITSIZE = 1.0   # unit_size_energy 1
DURATION = 2.0
ETA = 0.9

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def _model(unit: str) -> tuple[list, list]:
    """Entities and values of the fuel store, the unit on it and the reserve (module docstring)."""
    st_ents, st_vals = storage_rows("fuel_store", unit_size_energy=1.0, number_of_existing_storages=20.0,
                                    pack=b64_auto, described=True)
    grp = ["rs", "up", "electricity"]
    link = ["rs", "up", unit, "west"]
    entities = [["node", "fuel_store", None], ["unit", unit, None], ["unit__inputNode", [unit, "fuel_store"], None],
                ["unit__outputNode", [unit, "west"], None], ["upDown", "up", None], ["reserve", "rs", None],
                ["reserve__upDown__group", grp, None], ["reserve__upDown__unit__node", link, None]] + st_ents
    if unit == "chp_s":
        entities.append(["unit__outputNode", [unit, "heat"], None])     # a second output: an indirect unit
    values = st_vals + [
        ["node", "fuel_store", "node_type", b64("balance", "str")],
        ["node", "fuel_store", "inflow", b64(0.0, "float")],
        ["node", "fuel_store", "penalty_up", b64(10000.0, "float")],
        ["node", "fuel_store", "penalty_down", b64(10000.0, "float")],
        ["unit", unit, "conversion_method", b64("constant_efficiency", "str")],
        ["unit", unit, "efficiency", b64(ETA, "float")],
        ["unit", unit, "existing", b64(UNITSIZE, "float")],
        ["node", "west", "inflow", b64(-250.0, "float")],
        ["reserve__upDown__group", grp, "reserve_method", b64("timeseries_only", "str")],
        ["reserve__upDown__group", grp, "penalty_reserve", b64(1000.0, "float")],
        ["reserve__upDown__group", grp, "reservation", b64(50.0, "float")],
        ["reserve__upDown__group", grp, "reserve_duration", b64(DURATION, "float")],
        ["reserve__upDown__unit__node", link, "max_share", b64(1.0, "float")],
        ["reserve__upDown__unit__node", link, "reliability", b64(1.0, "float")],
    ]
    return entities, values


def _run(tmp_path_factory, alt: str, unit: str, chain: list[str], extra: list = ()) -> dict:
    entities, values = _model(unit)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values + list(extra), base_chain=chain,
                                  entities=entities)
    return steps


def _reserve(step, unit: str) -> pl.DataFrame:
    """``[d, t, value]``: v_reserve of ``unit`` (units of its unitsize)."""
    return (utf8(step.solution.value("v_reserve")).filter(pl.col("p") == unit)
            .group_by("d", "t").agg(pl.col("value").sum()))


def _state(step) -> pl.DataFrame:
    return (utf8(step.solution.value("v_state")).filter(pl.col("n") == "fuel_store")
            .select("d", "t", pl.col("value").alias("state")))


def _assert_floor_holds(step, unit: str, name: str) -> None:
    """The row exists for fuel_store and v_reserve·100·2/0.9 ≤ v_state·1 at every step."""
    over = cstr_over(build(step.flex_data), "reserve_storage_up_floor")
    assert over is not None and "fuel_store" in set(over["n"].to_list()), name
    both = _reserve(step, unit).join(_state(step), on=["d", "t"], how="inner")
    assert both.height > 0, name
    for d, t, res, state in both.select("d", "t", "value", "state").iter_rows():
        assert res * UNITSIZE * DURATION / ETA <= state * STATE_UNITSIZE + 1e-6, (name, d, t, res, state)


@pytest.mark.parametrize("unit", ["gen_s", "chp_s"])
def test_single_solve_commits_what_the_store_sustains(tmp_path_factory, unit) -> None:
    """9 MW (0.09 units) at every step, direct and indirect alike."""
    steps = _run(tmp_path_factory, f"rsd_single_{unit}", unit, SINGLE_CHAIN)
    step = list(steps.values())[-1]
    _assert_floor_holds(step, unit, unit)
    values = _reserve(step, unit)["value"].to_list()
    assert values and values == pytest.approx([20.0 * ETA / (UNITSIZE * DURATION)] * len(values), abs=1e-7)


def test_indirect_unit_conversion_coefficient(tmp_path_factory) -> None:
    """``conversion_flow_coeff`` 2 on the west output: one MW at west needs 2 units of weighted input
    (conversion_indirect), so the store must hold v_reserve·100·2·2/0.9 ⇒ v_reserve ≤ 20·0.9/400 = 0.045 (4.5 MW)."""
    coeff = [["unit__outputNode", ["chp_s", "west"], "conversion_flow_coeff", b64(2.0, "float")]]
    steps = _run(tmp_path_factory, "rsd_single_conv", "chp_s", SINGLE_CHAIN, coeff)
    values = _reserve(list(steps.values())[-1], "chp_s")["value"].to_list()
    assert values and values == pytest.approx([20.0 * ETA / (UNITSIZE * DURATION * 2.0)] * len(values), abs=1e-7)


def test_input_outside_the_conversion_backs_no_reserve(tmp_path_factory) -> None:
    """With a second input (coal_market) and ``conversion_flow_coeff`` 0 on the fuel_store input, the conversion
    never draws on the store: no floor row for it, and chp_s commits the full 50 MW reservation (0.5 units of 100)."""
    entities = [["unit__inputNode", ["chp_s", "coal_market"], None]]
    coeff = [["unit__inputNode", ["chp_s", "fuel_store"], "conversion_flow_coeff", b64(0.0, "float")]]
    ents, values = _model("chp_s")
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="rsd_single_zero", values=values + coeff,
                                  base_chain=SINGLE_CHAIN, entities=ents + entities)
    step = list(steps.values())[-1]
    over = cstr_over(build(step.flex_data), "reserve_storage_up_floor")
    assert over is None or "fuel_store" not in set(over["n"].to_list())
    values = _reserve(step, "chp_s")["value"].to_list()
    assert values and values == pytest.approx([0.5] * len(values), abs=1e-7)


def test_rolling_rolls_hold_the_floor(tmp_path_factory) -> None:
    rolling = [["solve", SOLVE, "solve_mode", b64("rolling_window", "str")],
               ["solve", SOLVE, "rolling_solve_horizon", b64(24.0, "float")],
               ["solve", SOLVE, "rolling_solve_jump", b64(12.0, "float")]]
    steps = _run(tmp_path_factory, "rsd_roll", "chp_s", SINGLE_CHAIN, rolling)
    assert len(steps) > 1
    for name, step in steps.items():
        _assert_floor_holds(step, "chp_s", name)


def test_nested_sub_solves_hold_the_floor(tmp_path_factory) -> None:
    nested = [["solve", "invest_5weeks", "contains_solves",
               b64({"type": "array", "value_type": "str", "data": []}, "array")]]
    steps = _run(tmp_path_factory, "rsd_nested", "chp_s", NESTED_CHAIN, nested)
    assert list(steps) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    for name, step in steps.items():
        _assert_floor_holds(step, "chp_s", name)
