"""A nested fix_quantity / fix_usage holds at the end of every period of the lower solve (item 151), end to end.

Database: ``tests.json`` chain init / west / coal / battery / bind_battery_forward plus an override alternative.
A storage solve ``st`` (single solve, hourly) over p2020 (timeset ``tsA``: t0001-t0002) and p2025 (``tsB``:
t0003-t0004) contains a dispatch solve ``dp`` over the same steps.  west needs 10 MWh at t0002 and nothing else
(inflow 0 elsewhere); coal_plant costs 20 / 0.4 = 50 CUR/MWh; the battery (node ``battery``, 20 MWh, starts full
with fix_start, no self-discharge, bind_forward_only) reaches west through ``battery_inverter`` (10 MW, efficiency
1).  The battery's energy is free, so the storage solve serves t0002 from it: it uses 10 MWh in p2020 and nothing
in p2025, and its level is 20 - 10 = 10 MWh at the end of p2020 (t0002) and of p2025 (t0004).

Before, the lower solve was fixed or capped only at the end of its last period (p2025).
"""
from __future__ import annotations

import pytest

from tests.engine._lp_rows import row_bounds
from tests.engine._unit_db import b64, build, make_db, run, utf8

pytestmark = pytest.mark.solver

_CHAIN = ["init", "west", "coal", "battery", "bind_battery_forward"]


def _f(x) -> list:
    return b64(float(x), "float")


def _s(x) -> list:
    return b64(x, "str")


def _arr(*xs) -> list:
    return b64({"value_type": "str", "data": list(xs)}, "array")


def _map(data: dict, index_name: str) -> list:
    return b64({"type": "map", "index_type": "str", "index_name": index_name,
                "data": [[k, v] for k, v in data.items()]}, "map")


def _values(method: str, *, rolling: bool = False, plans=("p2020", "p2025"), start: str = "fix_start") -> list:
    periods = _map({"p2020": "tsA", "p2025": "tsB"}, "period")
    vals = [["model", "flexTool", "solves", _arr("st")],
            ["timeset", "tsA", "timeline", _s("y2020")], ["timeset", "tsA", "timeset_duration",
                                                          _map({"t0001": 2.0}, "time")],
            ["timeset", "tsB", "timeline", _s("y2020")], ["timeset", "tsB", "timeset_duration",
                                                          _map({"t0003": 2.0}, "time")],
            ["node", "west", "inflow", _map({f"t{i:04d}": (-10.0 if i == 2 else 0.0) for i in range(1, 73)},
                                            "time")],
            ["connection", "battery_inverter", "efficiency", _f(1.0)],
            ["storage", "battery", "self_discharge_loss", _f(0.0)],
            ["storage", "battery", "unit_size_energy", _f(20.0)],
            ["storage", "battery", "storage_start_end_method", _s(start)],
            ["storage", "battery", "storage_state_start", _f(1.0)],
            ["storage", "battery", "storage_nested_method", _s(method)]]
    for solve in ("st", "dp"):
        vals += [["solve", solve, "solve_mode", _s("single_solve")],
                 ["solve", solve, "period_timeset", periods],
                 ["solve", solve, "realized_periods", _arr("p2020", "p2025")],
                 ["solve", solve, "years_represented", _map({"p2020": 5.0, "p2025": 5.0}, "period")]]
    vals += [["solve", "st", "contains_solves", _s("dp")],
             ["solve", "st", "plans_to_lower_solve_periods", _arr(*plans)]]
    if rolling:
        vals = [v for v in vals if not (v[1] == "dp" and v[2] == "solve_mode")]
        vals += [["solve", "dp", "solve_mode", _s("rolling_window")],
                 ["solve", "dp", "rolling_solve_horizon", _f(3.0)], ["solve", "dp", "rolling_solve_jump", _f(2.0)]]
    return vals


_ENTITIES = [["timeset", "tsA", None], ["timeset", "tsB", None], ["solve", "st", None], ["solve", "dp", None]]


def _steps(tmp_path_factory, alt: str, **kw) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, values=_values(**kw), base_chain=_CHAIN, entities=_ENTITIES)
    return run(tmp_path_factory, url, scen)


def _rows(step, family: str) -> dict[str, tuple[float, float]]:
    return row_bounds(build(step.flex_data), family, "battery,")


def test_fix_quantity_at_every_period_end(tmp_path_factory) -> None:
    steps = _steps(tmp_path_factory, "nse_q", method="fix_quantity")
    rows = _rows(steps["dp"], "node_balance_fix_quantity_eq_lower")
    assert rows == {"node_balance_fix_quantity_eq_lower[battery,p2020,t0002]": (pytest.approx(10.0),) * 2,
                    "node_balance_fix_quantity_eq_lower[battery,p2025,t0004]": (pytest.approx(10.0),) * 2}


def test_fix_usage_in_every_period(tmp_path_factory) -> None:
    steps = _steps(tmp_path_factory, "nse_u", method="fix_usage")
    caps = {k: hi for k, (_lo, hi) in _rows(steps["dp"], "node_storage_usage_fix_le").items()}
    assert caps == {"node_storage_usage_fix_le[battery,p2020,t0002]": pytest.approx(10.0),
                    "node_storage_usage_fix_le[battery,p2025,t0004]": pytest.approx(0.0, abs=1e-9)}


def test_fix_quantity_at_a_period_end_inside_a_roll(tmp_path_factory) -> None:
    """Rolling dispatch, horizon 3 h, jump 2 h: roll 1 (t0001-t0003) is fixed at the end of p2020 (t0002) and at its
    horizon end (p2025 t0003, the storage solve's level there: 10 MWh)."""
    steps = _steps(tmp_path_factory, "nse_qr", method="fix_quantity", rolling=True)
    first = next(s for k, s in steps.items() if k.startswith("dp_roll_"))
    assert utf8(first.flex_data.dt).rows() == [("p2020", "t0001"), ("p2020", "t0002"), ("p2025", "t0003")]
    assert _rows(first, "node_balance_fix_quantity_eq_lower") == {
        "node_balance_fix_quantity_eq_lower[battery,p2020,t0002]": (pytest.approx(10.0),) * 2,
        "node_balance_fix_quantity_eq_lower[battery,p2025,t0003]": (pytest.approx(10.0),) * 2}


def test_only_the_handed_periods_are_fixed(tmp_path_factory) -> None:
    """plans_to_lower_solve_periods p2020 only: the dispatch is fixed at the end of p2020 and not at the end of p2025,
    which the storage solve does not hand down.  (That such a node keeps its horizon-end conditions, e.g. the
    matching end of a free start, is tests/engine/constraints/test_storage_nested_every_period.py: a nested lower
    solve here starts from the upper plan, so it has no free start.)"""
    steps = _steps(tmp_path_factory, "nse_q1", method="fix_quantity", plans=("p2020",))
    assert set(_rows(steps["dp"], "node_balance_fix_quantity_eq_lower")) == {
        "node_balance_fix_quantity_eq_lower[battery,p2020,t0002]"}
    assert all(s.solution.optimal for s in steps.values())
