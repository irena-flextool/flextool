"""Storage prices for the solve below (``storage_nested_method`` *fix_price*) come from a solve that has prices; one with integers has those of the solve
with the integers fixed (``_orchestration/_fixed_integers.py``), and where that fails it hands none.

The model of ``test_nested_plan_start``: 10 MW of demand, PV, gas at 100 CUR/MWh, the storage S; ``up`` holds 2 x 96 h and contains the rolling
dispatch ``disp``.  A source at 60 CUR/MWh is behind the link src-e in units of 2 MW, which ``up`` can build in both periods (at most 4 MW).

With the link of any size, energy in store at the end of the second roll is worth 60 (discounted) and the third roll pays for 136 875 CUR of gas.
A price of 0 is wrong: the second roll emptied the store and the third paid 547 500.
"""
from __future__ import annotations

import polars as pl
import pytest
import spinedb_api as api

from tests._support.result_files import result_files
from tests.engine.test_nested_plan_start import STATE, _build
from tests.engine.test_storage_level_plan import _m

pytestmark = pytest.mark.solver

LINK = [("node", "src"), ("unit", "gs"), ("unit__outputNode", ("gs", "src")), ("connection", "link"),
        ("connection__node__node", ("link", "src", "e"))]
LINK_VALUES = [("node", "src", "node_type", "balance"), ("node", "src", "penalty_up", 1e4), ("node", "src", "penalty_down", 1e4),
               ("unit", "gs", "existing", 1000.0), ("unit", "gs", "conversion_method", "none"),
               ("unit__outputNode", ("gs", "src"), "other_operational_cost", 60.0),
               ("connection", "link", "virtual_unitsize", 2.0), ("connection", "link", "invest_method", "invest_total"),
               ("connection", "link", "invest_max_total", 4.0), ("connection", "link", "invest_cost", 0.5),
               ("connection", "link", "lifetime_technical", 20.0), ("connection", "link", "discount_rate", 0.0),
               ("solve", "up", "invest_periods", api.Array(["p1", "p2"])),
               ("solve", "up", "realized_invest_periods", api.Array(["p1", "p2"]))]
WHOLE = ("connection", "link", "capacity_integrality_method", "integer")
#: Integer start-ups that change nothing: no cost, no minimum load.
START_UPS = [("unit", "gas", "startup_method", "integer")]
RELAXED = ("solve", "up", "reduce_unit_detail_method", "integers")
ANY_SIZE = ("solve", "up", "reduce_network_detail_method", "whole_units")


@pytest.fixture
def no_second_solve(monkeypatch) -> None:
    """The solve with the integers fixed, which has the prices, fails."""
    from flextool.engine.solve._orchestration import _fixed_integers

    def fails(_sol):
        raise RuntimeError("no solution")

    monkeypatch.setattr(_fixed_integers, "_solve", fails)


def _steps(tmp_path_factory, values: list, entities: list = (), *, method: str = "fix_price") -> dict:
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool.db_handle import open_database_mapping

    def key(entity):
        return (entity,) if isinstance(entity, str) else entity

    url, work = _build(tmp_path_factory, layout="one_upper_one_lower", method=method, sbm="bind_forward_only")
    with open_database_mapping(url) as db:
        for cls, entity in entities:
            db.add_entity(entity_class_name=cls, entity_byname=key(entity))
            if cls in ("node", "unit", "connection"):
                db.add_or_update_entity_alternative(entity_class_name=cls, entity_byname=key(entity), alternative_name="a", active=True)
        for cls, entity, name, value in values:
            raw, kind = api.to_database(value)
            db.add_or_update_parameter_value(entity_class_name=cls, entity_byname=key(entity), parameter_definition_name=name,
                                             alternative_name="a", value=raw, type=kind)
        if entities or values:
            db.commit_session("the case")
    with result_files(False):
        return run_chain_from_db(url, "s", work_folder=work / "w", keep_solutions=True)


def _handed(step) -> list:
    """The prices the solve hands on, ``[(period, step, CUR/MWh)]``."""
    frame = step.handoff.fix_storage_price
    if frame is None:
        return []
    prices = frame.select(pl.col("period", "step").cast(pl.Utf8), pl.col("p_fix_storage_price").cast(pl.Float64))
    return prices.sort("period", "step").rows()


def _rolls(steps: dict, solve: str = "disp") -> list:
    return [step for name, step in steps.items() if name.startswith(solve)]


def _warned(coded_log) -> list[str]:
    return [line for line in coded_log().splitlines() if "W-0669" in line]


def test_whole_units_in_the_solve_above_give_its_prices(tmp_path_factory, coded_log) -> None:
    """The 10 MW of demand leave the whole link of 2 x 2 MW as full as one of any size: the same price of 60 and the same third roll."""
    steps = _steps(tmp_path_factory, [*LINK_VALUES, WHOLE], LINK)
    assert max(price for _d, _t, price in _handed(steps["up"])) == pytest.approx(60.0, rel=1e-3)
    assert _rolls(steps)[2].solution.obj == pytest.approx(136875.0, rel=1e-6)
    assert _warned(coded_log) == []


def test_integer_start_ups_in_the_solve_above_change_no_price(tmp_path_factory, coded_log) -> None:
    """They cost nothing and have no minimum load."""
    whole, plain = (_handed(_steps(tmp_path_factory, values)["up"]) for values in (START_UPS, []))
    assert len(whole) == 192 and whole == [(d, t, pytest.approx(p, rel=1e-6)) for d, t, p in plain]
    assert _warned(coded_log) == []


def test_whole_units_relaxed_in_the_solve_above_give_its_prices(tmp_path_factory, coded_log) -> None:
    linear = _steps(tmp_path_factory, LINK_VALUES, LINK)
    relaxed = _steps(tmp_path_factory, [*LINK_VALUES, WHOLE, ANY_SIZE], LINK)
    for steps in (linear, relaxed):
        assert max(price for _d, _t, price in _handed(steps["up"])) == pytest.approx(60.0, rel=1e-3)
        assert _rolls(steps)[2].solution.obj == pytest.approx(136875.0, rel=1e-6)
    assert _warned(coded_log) == []


def test_integer_start_ups_in_the_solve_above_hand_no_price_without_the_second_solve(tmp_path_factory, coded_log, no_second_solve) -> None:
    """The dispatch is then that of a storage that is handed nothing, not one whose energy is worth 0."""
    steps = _steps(tmp_path_factory, START_UPS)
    assert _warned(coded_log) == ["Warning: solve 'up' has no prices to hand on for a fix_price storage ('S') [W-0669]"]
    assert steps["up"].handoff.fix_storage_price is None
    alone = _steps(tmp_path_factory, START_UPS, method="fix_nothing")
    for priced, free in zip(_rolls(steps), _rolls(alone), strict=True):
        assert priced.flex_data.ndt_fix_storage_price is None
        assert priced.solution.obj == pytest.approx(free.solution.obj, rel=1e-9)


@pytest.mark.release_only
def test_start_ups_relaxed_in_the_solve_above_give_its_prices(tmp_path_factory, coded_log) -> None:
    relaxed, plain = (_steps(tmp_path_factory, values) for values in ([*START_UPS, RELAXED], []))
    assert _handed(relaxed["up"]) and _handed(relaxed["up"]) == [(d, t, pytest.approx(p, rel=1e-9)) for d, t, p in _handed(plain["up"])]
    assert _warned(coded_log) == []


def test_every_roll_of_a_rolling_solve_above_hands_no_price(tmp_path_factory, coded_log, no_second_solve) -> None:
    rolling = [("solve", "up", "solve_mode", "rolling_window"), ("solve", "up", "rolling_solve_horizon", 48.0),
               ("solve", "up", "rolling_solve_jump", 48.0), ("solve", "up", "realized_periods", api.Array([], value_type=str))]
    steps = _steps(tmp_path_factory, START_UPS + rolling)
    assert len(_rolls(steps, "up")) > 1 and all(_handed(step) == [] for step in steps.values())
    assert len(_warned(coded_log)) == 1


def test_the_prices_of_a_solve_further_up_pass_through(tmp_path_factory, coded_log, no_second_solve) -> None:
    """``top`` has prices (its integers are relaxed), ``up`` has none: the dispatch gets those of ``top``."""
    both = ["p1", "p2"]
    top = [("solve", "top", name, value) for name, value in {
        "solve_mode": "single_solve", "period_timeset": _m({"p1": "ts_full", "p2": "ts_full2"}, "period"),
        "years_represented": _m(dict.fromkeys(both, 1.0), "period"), "plans_to_lower_solve_periods": api.Array(both),
        "contains_solves": api.Array(["up"]), "reduce_unit_detail_method": "integers"}.items()]
    steps = _steps(tmp_path_factory, [*START_UPS, *top, ("model", "flextool", "solves", api.Array(["top"]))], [("solve", "top")])
    assert max(price for _d, _t, price in _handed(steps["top"])) > 0.0
    assert _handed(steps["up"]) == _handed(steps["top"])
    (line,) = _warned(coded_log)
    assert "'up'" in line
    assert _rolls(steps)[0].flex_data.ndt_fix_storage_price.filter(pl.col("n").cast(pl.Utf8) == STATE).height > 0
