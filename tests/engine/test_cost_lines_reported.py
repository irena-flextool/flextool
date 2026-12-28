"""The reported investment-type costs by event (cost lines), hand-derived, and their total against the objective.

Model: ``tests.json``, the single solve over p2020 … p2035 (5-year periods, run years 0, 5, 10, 15, horizon end 20),
social_discount_rate i = 5 %, discount_offset_investment 1 (each year's payment at its end): v = 1/1.05, the
investment factor of a period F(d) = Σ_{k in d} v^(k+1), S[a, b) = Σ_{k=a}^{b−1} v^(k+1), D(t) = v^t.  Each case is a
plant like coal_plant (which is left out), in one of three models (:data:`MODELS`): no automatic replacement, replacements
of new capacity, a replacement of existing capacity.  Without existing capacity (unless stated), fixed_cost 0, invest_cost 1000 CUR/kW (C = 1e6 CUR/MW), net_salvage_value
200 CUR/kW (S = 2e5), lifetime_technical L = payback 10, discount_rate r; 100 MW built at p2020 (pinned), af(r, n) =
r / (1 − (1+r)^−n), A = C·af(r, L), a_salv = S·(1+r)^−L·af(r, L).  Per the objective (invest_cost_p,
divest_built_cost_p), the oracle in each docstring:

* An investment (reinvest_choice, r = i): *investment* at p2020 = 100·A·S[0, 10) = 100 M (the loan is worth C at r = i);
  *salvage end of life* at p2030 (its end of life) = −100·a_salv·S[0, 10) = −100·S·v^10 = −12.278265 M.
* Its retirement (the 100 MW retired at p2025): *retirement* at p2025 = 100·(A·S[0, 5) + D(5)·A·ā(r, 5) − A·S[0, 10)) (the
  payments to the start of p2025 and the balance then, less the capital charged for the plant's years in service),
  0 at r = i and −3.932374 M at r = 8 % (investment 115.076621 M); *salvage economic* at p2025 = −100·S·D(5) =
  −15.670523 M; the end-of-life credit is given back at p2030 (+100·a_salv·S[0, 10)), so *salvage end of life* is 0.
* A reinvest_automatic plant (reinvest_automatic, r = i): the plant of p2020 serves [0, 10), its replacement (at the same values) [10, 20):
  *investment* 100 M at p2020, *replacement* 100·A·S[10, 20) = 61.391325 M at p2030, *salvage replaced*
  −12.278265 M at p2030 and −100·a_salv·S[10, 20) = −7.537790 M at the last period p2035 (its life ends at the
  horizon end).
* A plant past the horizon (reinvest_choice, L = 15, built at p2030): in service [10, 20) inside the horizon (its
  end of life 25 is past it), *investment* 100·A·S[10, 20) = 45.670825 M at p2030, *salvage end of life* the
  horizon share of its credit, −100·a_salv·S[10, 20) = −4.393690 M, at the last period p2035 (its full salvage
  value would be −100·S·v^25 = −5.906055 M).
* Existing capacity: 100 MW existing of age 5 (lifetime 10: end of life at year 5, the start of p2025) that may retire (pinned to
  retire nothing): its salvage credit a_x = S·(1+r)^−5·af(r, 5) over its service years [0, 5), *salvage
  pre-existing* −100·a_x·S[0, 5) = −100·S·v^5 = −15.670523 M at p2025 (r = i), an objective constant.

The cost table shows the four salvage causes as one *salvage* line (their sum per period); ``summary_solve.csv``
keeps them apart (each cause's total over the periods and the plants of the model).  The single solves' "Total cost counted in the objective" is
the solver objective (the constants of existing capacity excluded).
"""
from __future__ import annotations

import pandas as pd
import pytest

from flextool.engine.preprocess.params._cost_lines import SALVAGE, SALVAGE_CAUSES
from tests.db_utils import b64_map
from tests.engine._unit_db import PLANT, b64, beside_coal_plant, inactive
from tests.engine.test_chain_costs import MEGA, _no_battery_invest, _write_csv
from tests.engine.test_user_constraint_capacity_terms import SINGLE

PERIODS = ("p2020", "p2025", "p2030", "p2035")
RATE = 0.05
V = 1.0 / 1.05
C, S, MW = 1e6, 2e5, 100.0


def af(r: float, n: float) -> float:
    return r / (1.0 - (1.0 + r) ** -n)


def span(a: int, b: int) -> float:
    return sum(V ** (k + 1) for k in range(a, b))


def abar(r: float, x: float) -> float:
    return (1.0 - (1.0 + r) ** -x) / r


def _pins(at: dict[str, float]) -> list:
    return b64_map({d: at.get(d, 0.0) for d in PERIODS})


def _values(plant: str, *, r: float = RATE, method: str = "reinvest_choice", life: float = 10.0, built: str = "p2020",
            retired: dict[str, float] | None = None, existing: float = 0.0, fixed: float = 0.0, age: float | None = None) -> list:
    values = [["unit", plant, "existing", b64(existing, "float")],
              ["unit", plant, "fixed_cost", b64(fixed, "float")],
              ["unit", plant, "invest_cost", b64(1000.0, "float")],
              ["unit", plant, "net_salvage_value", b64(200.0, "float")],
              ["unit", plant, "lifetime_technical", b64(life, "float")],
              ["unit", plant, "discount_rate", b64(r, "float")],
              ["unit", plant, "lifetime_method", b64(method, "str")],
              ["unit", plant, "invest_method", b64("invest_retire_period", "str")],
              ["unit", plant, "invest_min_period", _pins({built: MW} if built else {})],
              ["unit", plant, "invest_max_period", _pins({built: MW} if built else {})],
              ["unit", plant, "retire_min_period", _pins(retired or {})],
              ["unit", plant, "retire_max_period", _pins(retired or {})]]
    return values if age is None else [*values, ["unit", plant, "age_at_model_start", b64(age, "float")]]


#: model: {plant: its case, as arguments of :func:`_values`}.
MODELS = {
    "choice": {"invest": {}, "loan_5": dict(retired={"p2025": MW}), "loan_8": dict(r=0.08, retired={"p2025": MW}),
               "past_horizon": dict(life=15.0, built="p2030"), "with_fixed_cost": dict(retired={"p2025": MW}, fixed=10.0),
               "existing_aged": dict(built="", existing=MW, age=5.0)},
    "automatic": {"automatic": dict(method="reinvest_automatic"),
                  "auto_retired": dict(method="reinvest_automatic", retired={"p2025": MW})},
    "existing": {"existing_auto_retired": dict(method="reinvest_automatic", built="", existing=MW, retired={"p2025": MW}, age=0.0)}}


@pytest.fixture(scope="module")
def reported(tmp_path_factory):
    """``reported(model)``: ``(cost_unit_discounted__d, the summary rows)`` of a model of :data:`MODELS`, solved once."""
    done: dict[str, tuple[pd.DataFrame, dict[str, float]]] = {}

    def get(model: str) -> tuple[pd.DataFrame, dict[str, float]]:
        if model not in done:
            entities, values = beside_coal_plant(MODELS[model])
            values += [["model", "flexTool", "social_discount_rate", b64(RATE, "float")],
                       ["model", "flexTool", "discount_offset_investment", b64(1.0, "float")], inactive("unit", PLANT),
                       *(row for plant, case in MODELS[model].items() for row in _values(plant, **case))]
            out = _write_csv(tmp_path_factory, f"lines_{model}", values, _no_battery_invest(SINGLE), entities=entities)
            done[model] = pd.read_csv(out / "cost_unit_discounted__d.csv"), _summary(out)
        return done[model]

    return get


def _summary(out) -> dict[str, float]:
    import csv
    rows: dict[str, float] = {}
    with open(out / "summary_solve.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                try:
                    rows[row[0]] = float(row[1])
                except ValueError:
                    continue
    return rows


def _model_of(plant: str) -> str:
    (model,) = [m for m, plants in MODELS.items() if plant in plants]
    return model


def _table(reported, plant: str) -> pd.DataFrame:
    """The rows of *plant* in ``cost_unit_discounted__d``, by period."""
    table = reported(_model_of(plant))[0]
    return table[table["unit"] == plant].set_index("period")


def _assert_lines(reported, plant: str) -> None:
    """The amounts of *plant* in :data:`WANT` ((period, line by cause) → M CUR, 0 elsewhere) in the cost table, the salvage
    causes summed in its salvage line."""
    def shown(line: str) -> str:
        return SALVAGE if line in SALVAGE_CAUSES else line
    table, in_table = _table(reported, plant), {}
    for (d, line), amount in WANT[plant].items():
        in_table[(d, shown(line))] = in_table.get((d, shown(line)), 0.0) + amount
    lines = INVEST_LINES + (PRE_EXISTING[_model_of(plant)] if plant.startswith("existing_") else ())
    for d in PERIODS:
        for line in dict.fromkeys(shown(li) for li in lines):
            got = table.loc[d, line] * MEGA if d in table.index else 0.0
            assert got == pytest.approx(in_table.get((d, line), 0.0) * MEGA, rel=1e-6, abs=1.0), (d, line)


def _assert_objective(summary: dict[str, float]) -> None:
    (objective,) = [v for k, v in summary.items() if k.startswith("y2020")]
    assert summary["Total cost counted in the objective (M CUR)"] == pytest.approx(objective, rel=1e-9)


INVEST_LINES = ("investment", "replacement", "retirement", "salvage end of life", "salvage replaced",
                "salvage economic")
#: The lines of existing capacity per model: an investment only where a replacement of it can come online.
PRE_EXISTING = {"choice": ("salvage pre-existing",), "existing": ("investment pre-existing", "salvage pre-existing")}
_RETIRED = {("p2020", "investment"): 100.0, ("p2025", "retirement"): 0.0, ("p2025", "salvage economic"): -15.670523}
#: The lines of each plant, M CUR; derived in the module docstring and in the tests.
WANT = {
    "invest": {("p2020", "investment"): 100.0, ("p2030", "salvage end of life"): -12.278265},
    "loan_5": _RETIRED, "with_fixed_cost": _RETIRED,
    "loan_8": {**_RETIRED, ("p2020", "investment"): 115.076621, ("p2025", "retirement"): -3.932374},
    "past_horizon": {("p2030", "investment"): 45.670825, ("p2035", "salvage end of life"): -4.393690},
    "automatic": {("p2020", "investment"): 100.0, ("p2030", "replacement"): 61.391325,
                  ("p2030", "salvage replaced"): -12.278265, ("p2035", "salvage replaced"): -7.537790},
    "auto_retired": {("p2020", "investment"): 100.0, ("p2025", "salvage economic"): -15.670523},
    "existing_auto_retired": {
        ("p2025", "salvage economic"): -15.670523, ("p2030", "investment pre-existing"): 61.391325, ("p2030", "replacement"): -61.391325,
        ("p2030", "salvage pre-existing"): -12.278265, ("p2030", "salvage replaced"): 12.278265,
        ("p2035", "salvage pre-existing"): -7.537790, ("p2035", "salvage replaced"): 7.537790},
    "existing_aged": {("p2025", "salvage pre-existing"): -15.670523}}


@pytest.mark.solver
@pytest.mark.parametrize("model", MODELS)
def test_summary_has_each_line_and_the_objective(reported, model) -> None:
    """``summary_solve.csv``: each line's total over the periods and the plants, each salvage cause apart, and a total that is
    the solver's objective."""
    summary = reported(model)[1]
    for line in INVEST_LINES + PRE_EXISTING.get(model, ()):
        total = sum(amount for plant in MODELS[model] for (_, li), amount in WANT[plant].items() if li == line)
        assert summary[f"{line[0].upper()}{line[1:]} (M CUR)"] == pytest.approx(total, rel=1e-6, abs=1e-6), line
    _assert_objective(summary)


@pytest.mark.solver
def test_investment_and_its_salvage_at_the_end_of_life(reported) -> None:
    _assert_lines(reported, "invest")


@pytest.mark.solver
@pytest.mark.parametrize("plant, r", [("loan_5", 0.05), ("loan_8", 0.08)])
def test_retirement_settles_the_loan_and_receives_the_salvage(reported, plant, r) -> None:
    a, want = C * af(r, 10.0), WANT[plant]
    assert MW * (a * span(0, 5) + V ** 5 * a * abar(r, 5.0) - a * span(0, 10)) / MEGA == pytest.approx(
        want[("p2025", "retirement")], abs=1e-6)
    assert MW * a * span(0, 10) / MEGA == pytest.approx(want[("p2020", "investment")], abs=1e-6)
    _assert_lines(reported, plant)


@pytest.mark.solver
def test_replacement_of_a_reinvest_automatic_plant(reported) -> None:
    _assert_lines(reported, "automatic")


@pytest.mark.solver
def test_retiring_a_reinvest_automatic_build_takes_its_replacement_back_where_it_was_reported(
        reported) -> None:
    """The reinvest_automatic plant of p2020 (r = i, L = 10) retired at p2025, before its replacement comes online
    at p2030.  *retirement* at p2025 holds only the plant's own settlement, 100·(A·S[0, 5) + D(5)·A·ā(r, 5) −
    A·S[0, 10)) = 0 at r = i.  The replacement is never built: its capital, 100·A·S[10, 20) = 61.391325 M, is taken
    back under *replacement* at p2030, where the investment lines put it, so *replacement* nets to 0 there.  The
    salvage credits of both plants (−12.278265 M at p2030, −7.537790 M at p2035) are given back in *salvage replaced*
    (0), and the salvage value is received at p2025, −100·S·D(5) = −15.670523 M."""
    a = C * af(RATE, 10.0)
    assert MW * (a * span(0, 5) + V ** 5 * a * abar(RATE, 5.0) - a * span(0, 10)) == pytest.approx(0.0, abs=1e-3)
    assert MW * a * span(10, 20) / MEGA == pytest.approx(61.391325, abs=1e-6)
    _assert_lines(reported, "auto_retired")


@pytest.mark.solver
def test_retiring_existing_reinvest_automatic_capacity_takes_its_replacement_back_where_it_was_reported(
        reported) -> None:
    """100 MW existing reinvest_automatic capacity (age 0, L = 10: replaced at p2030, at the same values) retired at
    p2025.  The replacement is an objective constant, *investment pre-existing* 100·A·S[10, 20) = 61.391325 M at
    p2030; the retirement takes it back under *replacement* in the same period, −61.391325 M, so the two net to 0
    there, and *retirement* holds only the settlement of the plant in service, which has no contract (0).  The
    salvage credits of the plant and its replacement, *salvage pre-existing* −100·S·v^10 = −12.278265 M at p2030 and
    −100·a_salv·S[10, 20) = −7.537790 M at p2035, are given back in *salvage replaced*, and the salvage value is
    received at p2025, −100·S·D(5) = −15.670523 M."""
    _assert_lines(reported, "existing_auto_retired")


@pytest.mark.solver
def test_a_plant_past_the_horizon_reports_the_horizon_share_of_its_salvage(reported) -> None:
    a, a_salv = C * af(RATE, 15.0), S * 1.05 ** -15 * af(RATE, 15.0)
    assert MW * a * span(10, 20) / MEGA == pytest.approx(45.670825, abs=1e-6)
    assert -MW * a_salv * span(10, 20) / MEGA == pytest.approx(-4.393690, abs=1e-6)
    _assert_lines(reported, "past_horizon")


@pytest.mark.solver
def test_salvage_credit_of_existing_capacity(reported) -> None:
    """It is the only cost of the existing capacity: no fixed cost and no replacement."""
    a_x = S * 1.05 ** -5 * af(RATE, 5.0)
    assert -MW * a_x * span(0, 5) / MEGA == pytest.approx(-15.670523, abs=1e-6)
    _assert_lines(reported, "existing_aged")
    table = _table(reported, "existing_aged")
    pre_existing = {c: table[c].sum() for c in ("fixed cost pre-existing", *PRE_EXISTING["existing"]) if c in table.columns}
    assert pre_existing.pop("salvage pre-existing") == pytest.approx(-15.670523, rel=1e-6)
    assert not any(pre_existing.values())


@pytest.mark.solver
def test_fixed_costs_of_a_retired_build_in_each_period_add_up_to_the_objective(reported) -> None:
    """The retirement case (the 100 MW built at p2020 retired at p2025) with fixed_cost 10 CUR/kW a year (1e4 CUR/MW) and the default
    discount_offset_operations 0.5: S_op[a, b) = Σ_{k=a}^{b−1} 1.05^−(k+0.5), S_op[0, 5) = 4.436393, S_op[5, 10) =
    3.476030.  The plant would serve [0, 10); its fixed cost is reported in each period it is paid, from the
    capacity of its cohort: *fixed cost invested* 100·1e4·S_op[0, 5) = 4.436393 M at p2020 and 100·1e4·S_op[5, 10)
    = 3.476030 M at p2025 (the retired MW still count there, until the end of life at p2030), and the retirement
    saves the same p2025 amount, *fixed cost reduction of divestments* −3.476030 M at p2025; nothing from p2030.
    The objective then holds the fixed cost of p2020 only, and the reported total is the solver objective."""
    def s_op(a: int, b: int) -> float:
        return sum(1.05 ** -(k + 0.5) for k in range(a, b))

    assert (s_op(0, 5), s_op(5, 10)) == (pytest.approx(4.436393, abs=1e-6), pytest.approx(3.476030, abs=1e-6))
    _assert_lines(reported, "with_fixed_cost")
    table, summary = _table(reported, "with_fixed_cost"), reported("choice")[1]     # no other plant has a fixed cost
    invested = {"p2020": 4.436393, "p2025": 3.476030}
    divested = {"p2025": -3.476030}
    for d in PERIODS:
        got_inv = table.loc[d, "fixed cost invested"] if d in table.index else 0.0
        got_div = table.loc[d, "fixed cost reduction of divestments"] if d in table.index else 0.0
        assert got_inv == pytest.approx(invested.get(d, 0.0), abs=1e-6), d
        assert got_div == pytest.approx(divested.get(d, 0.0), abs=1e-6), d
    assert summary["Fixed costs for invested entities (M CUR)"] == pytest.approx(4.436393 + 3.476030, abs=1e-6)
    assert summary["Fixed cost removal due to divested entities (M CUR)"] == pytest.approx(-3.476030, abs=1e-6)
    _assert_objective(summary)


@pytest.mark.solver
def test_benders_prices_the_cost_lines_of_the_monolith(tmp_path_factory) -> None:
    """``lh2_three_region_invest`` (a Benders investment solve over three regions, then a dispatch solve): wind_A
    (reinvest_choice, retirement allowed) builds 100 MW and retires 40 MW of them in y2030 (the fixture of
    ``test_retire_built_cohorts``).  The Benders solve's cost lines (per MW of each investment and retirement) are
    those of the same solve without decomposition, they add up to its coefficients, and the decisions they price
    are the same; so the costs the lines give are the monolith's.  (Its result tables come from its final solve,
    item 287: ``test_benders_final_solve.py`` compares them with the monolith's.)"""
    import polars as pl

    from tests.engine._unit_db import RunCache, utf8
    from tests.engine.test_retire_built_cohorts import LH2_JSON, WIND
    values = [["unit", WIND, "existing", b64(0.0, "float")],
              ["unit", WIND, "lifetime_method", b64("reinvest_choice", "str")],
              ["unit", WIND, "invest_method", b64("invest_retire_period", "str")],
              ["unit", WIND, "net_salvage_value", b64(100_000.0, "float")],
              ["unit", WIND, "invest_max_period", b64_map({"y2030": 100.0})],
              ["unit", WIND, "retire_max_period", b64_map({"y2030": 40.0})]]
    runs = RunCache()
    steps = {}
    for kind, extra in (("benders", []), ("monolith", [["solve", "lh2_invest", "decomposition", b64("none", "str")]])):
        got, _, _ = runs.get(tmp_path_factory, alt=f"lines_lh2_{kind}", values=values + extra,
                             base_chain=["lh2_three_region", "lh2_three_region_invest"], fixture_json=LH2_JSON)
        steps[kind] = next(s for name, s in got.items() if "lh2_invest" in name)
    assert steps["benders"].is_benders and not steps["monolith"].is_benders
    for field, keys in (("edl_invest_lines_run", ("e", "d", "line", "d_report")),
                        ("cdl_divest_built_lines", ("e", "cohort", "d", "line", "d_report"))):
        frames = [getattr(steps[k].flex_data, field).filter(pl.col("e") == WIND).sort(*keys)
                  for k in ("benders", "monolith")]
        assert frames[0].height > 0, field
        assert frames[0].select(keys).equals(frames[1].select(keys)), field
        assert frames[0]["value"].to_list() == pytest.approx(frames[1]["value"].to_list(), rel=1e-12), field
    built = steps["benders"].flex_data
    lines = built.cdl_divest_built_lines.group_by("e", "cohort", "d").agg(pl.col("value").sum())
    coef = utf8(built.cd_divest_built_cost.frame).join(lines, on=["e", "cohort", "d"], how="left")
    assert coef["value"].to_list() == pytest.approx(coef["value_right"].fill_null(0.0).to_list(), rel=1e-12)
    retired = [utf8(steps[k].handoff.realized_retire).filter(pl.col("entity") == WIND)["value"].to_list()
               for k in ("benders", "monolith")]
    assert retired[0] == pytest.approx(retired[1], rel=1e-9)
    assert retired[0] == pytest.approx([40.0], rel=1e-9)
    runs.clear()
