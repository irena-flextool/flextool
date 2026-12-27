"""The capacity margin applies in the solve's investment periods only (#69).

    vq_capacity_margin[g,d],  capacityMargin[g,d,t]   ∀ g ∈ groupCapacityMargin, d ∈ D_inv
    D_inv = period_invest ∩ periods of dt
    period_invest = invest_periods_of_current_solve ∪ the branch periods of those anchors

``reference/groups.md`` and the schema say the capacity margin is "used only by the investment mode", and GMPL built it
for ``d ∈ period_invest`` only.  Before the fix it was built in every period of every solve: dispatch solves,
rolling rolls, stochastic dispatch and look-ahead periods paid the margin penalty.  A period label has no dt,
so a stochastic fan contributes its forecast branch periods, one row per forecast.

Every case uses an absolute margin of 100 000 MW (far above any capacity), so a built row always has a slack.
Databases are built from JSON (never a checked-in ``.sqlite``).
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from tests._support.coded_warnings import capture_coded
from tests.db_utils import FIXTURES, b64_map, scenario_chain
from tests.engine._lp_rows import assert_same_lp
from tests.engine._unit_db import PLANT_CHAIN, RunCache, b64, build, cstr_over, utf8, write_run_outputs
from tests.model._weekly_rolling import NESTED_CHAIN, NESTED_PERIODS, NO_CHILD_SOLVES

TESTS_JSON = FIXTURES / "tests.json"
STOCHASTICS_JSON = FIXTURES / "stochastics.json"
RECOURSE_JSON = FIXTURES / "stoch_two_period_invest.json"
BIG = 100000.0
_RUNS = RunCache()


def periods_array(periods: list[str]) -> list:
    return b64({"value_type": "str", "data": periods, "index_name": "period"}, "array")


def margin(group: str) -> list:
    return [["group", group, "capacity_margin_absolute", b64(BIG)],
            ["group", group, "capacity_margin_method", b64("absolute")]]


ELEC_G = [["group", "elec_g", None], ["group__node", ["elec_g", "demand_node"], None]]
CM_G = [["group", "cm_g", None], ["group__node", ["cm_g", "elec"], None]]


def _get(tmp_path_factory, name: str, values: list, chain: list[str], fixture: Path = TESTS_JSON, *,
         entities: list | None = None, results: bool = False) -> tuple[dict, Path, str]:
    steps, folder, scenario = _RUNS.get(tmp_path_factory, alt=f"cm_{name}", values=values, base_chain=chain,
                                        fixture_json=fixture, entities=entities, results=results)
    assert steps and all(step.solution is not None for step in steps.values())
    return steps, folder, scenario


def _rows(step) -> int:
    over = cstr_over(build(step.flex_data), "capacityMargin")
    return 0 if over is None else over.height


def _slack(step) -> dict[str, float]:
    """``period -> vq_capacity_margin`` of the solve ({} when the variable does not exist)."""
    try:
        v = step.solution.value("vq_capacity_margin")
    except KeyError:
        return {}
    if v is None:
        return {}
    return {d: float(x) for d, x in utf8(v).select("d", "value").iter_rows()}


def _assert_no_margin(steps: dict, without: dict) -> None:
    """No row and no slack in any solve, and each LP is that of the run *without* the margin."""
    assert list(steps) == list(without)
    for name, step in steps.items():
        assert _rows(step) == 0, name
        assert _slack(step) == {}, name
        assert_same_lp(step, without[name])


# ---------------------------------------------------------------------------
# Solves without investment periods: no capacity margin

SOLVE = "y2020_2day_dispatch"
#: The solve in two rolls of 24 h.
ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(24.0)],
         ["solve", SOLVE, "rolling_solve_jump", b64(24.0)]]


def test_no_margin_in_rolling_dispatch(tmp_path_factory) -> None:
    """Rolling dispatch: no row or slack in any roll.  Before: a row per step, and the penalty of the shortfall in each
    roll's objective."""
    steps, _, _ = _get(tmp_path_factory, "roll", ROLLS + margin("capacity_margin"), PLANT_CHAIN)
    without, _, _ = _get(tmp_path_factory, "roll_free", ROLLS, PLANT_CHAIN)
    assert len(steps) == 2
    _assert_no_margin(steps, without)


def test_no_margin_in_stochastic_dispatch(tmp_path_factory) -> None:
    """``2_day_stochastic_dispatch``: no rows (before 240)."""
    chain = scenario_chain(STOCHASTICS_JSON, "2_day_stochastic_dispatch")
    steps, _, _ = _get(tmp_path_factory, "stoch", margin("elec_g"), chain, STOCHASTICS_JSON, entities=ELEC_G)
    without, _, _ = _get(tmp_path_factory, "stoch_free", [], chain, STOCHASTICS_JSON, entities=ELEC_G)
    _assert_no_margin(steps, without)


def test_margin_in_invest_solve_not_in_dispatch_solve(tmp_path_factory) -> None:
    """Invest solve → full-year dispatch solve: the invest solve has 20 rows and one slack, the dispatch solve
    none and objective 0.  Before: the dispatch solve had 72 rows and paid 65 192 500 000 of margin penalty."""
    steps, _, _ = _get(tmp_path_factory, "invdisp", margin("capacity_margin"),
                       scenario_chain(TESTS_JSON, "5weeks_invest_fullYear_dispatch_coal_wind"))
    inv, disp = steps["invest_1year_5weeks"], steps["y2020_fullYear_dispatch"]
    assert _rows(inv) == 20
    assert set(_slack(inv)) == {"p2020"}
    assert _rows(disp) == 0
    assert _slack(disp) == {}
    assert float(disp.solution.obj) == pytest.approx(0.0, abs=1e-6)


LOOK_AHEAD = dict(values=margin("capacity_margin") + [["solve", "y2020_5week", "invest_periods", periods_array(["p2020"])]],
                  chain=["init", "west", "coal", "coal_invest", "wind", "wind_invest", "5weeks"])


def test_margin_only_in_invest_periods(tmp_path_factory) -> None:
    """``y2020_5week`` with dt periods p2020 + p2025 and ``invest_periods [p2020]``: rows and slack only for
    p2020 (before: 40 rows, slacks on both periods)."""
    steps, _, _ = _get(tmp_path_factory, "lookahead", **LOOK_AHEAD, results=True)
    (step,) = steps.values()
    over = cstr_over(build(step.flex_data), "capacityMargin")
    assert over.height == 20
    assert set(over["d"].to_list()) == {"p2020"}
    assert set(_slack(step)) == {"p2020"}


def test_margin_in_nested_investment_sub_solves(tmp_path_factory) -> None:
    """Nested investment: each ``invest_5weeks_<p>`` sub-solve keeps the rows of its own invest periods, 20 per period."""
    steps, _, _ = _get(tmp_path_factory, "nested", [NO_CHILD_SOLVES, *margin("capacity_margin")], NESTED_CHAIN)
    assert list(steps) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    for name, step in steps.items():
        periods = sorted(set(utf8(step.flex_data.dt)["d"].to_list()))
        assert _rows(step) == 20 * len(periods), name
        assert sorted(_slack(step)) == periods, name
        assert sorted(utf8(step.flex_data.period_invest)["d"].to_list()) == periods, name


#: A second margin group, whose margin is given for p2025 only (a period of ``model.periods_available``).
LATE_G = [["group", "late", None], ["group__node", ["late", "west"], None]]
LATE = [["group", "late", "capacity_margin_method", b64("absolute")],
        ["group", "late", "capacity_margin_absolute", b64_map({"p2025": 5.0})],
        ["model", "flexTool", "periods_available", periods_array(["p2020", "p2025"])]]


@pytest.mark.parametrize("storage", [True, False], ids=["with-storage", "no-storage-node"])
def test_rolling_with_invest_periods_builds_no_margin(tmp_path_factory, storage) -> None:
    """A rolling solve with ``invest_periods [p2020]``: every roll's dt is in p2020, but a roll builds no
    investment (no investment column whatever the data), so no roll builds the margin, and its LP is that of the
    solve without the margin and without invest_periods.  Before: a row per step of the roll's horizon and a slack on
    p2020 in each.  The same without a storage: the roll is recognised without storage data.  As a roll has no margin,
    the map of the group ``late`` need not give p2020 (a single investment solve stops on such a map).

    The results: the run notes no shortfall (W-0530), the slack table has no value for p2020 and the costs have no
    capacity margin penalty."""
    chain = [*PLANT_CHAIN, "battery"] if storage else PLANT_CHAIN
    with capture_coded() as got:
        steps, folder, scenario = _get(
            tmp_path_factory, f"roll_invest_{storage}", ROLLS + margin("capacity_margin") + LATE
            + [["solve", SOLVE, "invest_periods", periods_array(["p2020"])]], chain, entities=LATE_G, results=storage)
    assert "W-0530" not in got.codes()
    without, _, _ = _get(tmp_path_factory, "roll_free", ROLLS, chain)
    assert len(steps) == 2
    for name, step in steps.items():
        fd = step.flex_data
        assert fd.solve_is_rolling, name
        assert (fd.nodeState is not None and fd.nodeState.height > 0) == storage, name
        assert fd.period_invest.height == 1, name
        assert sorted(utf8(fd.groupCapacityMargin)["g"].to_list()) == ["capacity_margin", "late"], name
    _assert_no_margin(steps, without)
    if storage:
        out = _csv_outputs(tmp_path_factory, steps, folder, scenario)
        table = out / "slack__capacity_margin__d.csv"
        assert not table.exists() or all(v in ("", "0", "0.0") for r in _csv_rows(table) for k, v in r.items()
                                         if k not in ("solve", "period")), _csv_rows(table)
        costs = _csv_rows(out / "annualized_costs__d.csv")
        assert costs and all(float(r.get("capacity margin penalty") or 0.0) == 0.0 for r in costs)


def _recourse(tmp_path_factory) -> tuple[dict, Path, str]:
    return _get(tmp_path_factory, "recourse", margin("cm_g"), scenario_chain(RECOURSE_JSON, "recourse"), RECOURSE_JSON,
                entities=CM_G, results=True)


def test_recourse_keeps_branch_periods(tmp_path_factory) -> None:
    """Recourse investment: the margin keeps its rows in the forecast branch periods; the period labels p2035 /
    p2040 have no dispatch, so no margin row: 4 branch periods × 3 steps = 12 rows (18 when the labels had
    rows), slacks on the four branch periods."""
    (step,) = _recourse(tmp_path_factory)[0].values()
    assert _rows(step) == 12
    assert sorted(_slack(step)) == ["p2035_high", "p2035_low", "p2040_high", "p2040_low"]


# ---------------------------------------------------------------------------
# Outputs


def _csv_outputs(tmp_path_factory, steps: dict, folder: Path, scenario: str) -> Path:
    out = tmp_path_factory.mktemp("cm_out")
    write_run_outputs(steps, folder, scenario, out, write_methods=("parquet", "csv"))
    return out / "output_csv" / scenario


def _csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_outputs_look_ahead_period_without_margin(tmp_path_factory) -> None:
    """Look-ahead p2025 has no margin: the outputs are written, the p2025 slack cell is empty and its capacity
    margin penalty is 0."""
    out = _csv_outputs(tmp_path_factory, *_get(tmp_path_factory, "lookahead", **LOOK_AHEAD, results=True))
    slack = {r["period"]: r["capacity_margin"] for r in _csv_rows(out / "slack__capacity_margin__d.csv")}
    assert slack["p2025"] == ""
    assert slack["p2020"] != ""
    costs = {r["period"]: r["capacity margin penalty"] for r in _csv_rows(out / "annualized_costs__d.csv")}
    assert float(costs["p2025"]) == 0.0


def test_outputs_recourse(tmp_path_factory) -> None:
    """Recourse with the margin: the outputs are written; the period labels p2035 / p2040 have no dispatch, so
    their slack cells are empty; every forecast branch period has its own slack in the LP, and none of those
    unrealized rows reaches the normal outputs (they hold realized rows only)."""
    steps, folder, scenario = _recourse(tmp_path_factory)
    out = _csv_outputs(tmp_path_factory, steps, folder, scenario)
    slack = {r["period"]: r["cm_g"] for r in _csv_rows(out / "slack__capacity_margin__d.csv")}
    assert slack == {"p2035": "", "p2040": ""}
    (step,) = steps.values()
    assert all(_slack(step)[d] > 0 for d in ("p2035_high", "p2035_low", "p2040_high", "p2040_low"))
