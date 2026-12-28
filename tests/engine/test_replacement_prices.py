"""The investment cost of a ``reinvest_automatic`` plant: its chain of replacements, each at the values of the period
it comes online (``_npv.chain_lumps``), on hand-derived cases.

Model: ``tests.json``, the single solve over p2020 … p2035 (5-year periods, run years 0, 5, 10, 15, horizon end
20, end_of_life_method closest_seam).  coal_plant: lifetime_method reinvest_automatic, discount_rate r = 5 %,
social_discount_rate i = 5 %, discount_offset_investment 1 (each year's payment at its end), fixed_cost 0.
Per MW, with C = 1000·invest_cost of the period a generation comes online (the plant as constructed)::

    A(C, n) = C·r / (1 − (1+r)^−n)       (offset 1: the timing factor (1+r)^(off−1) is 1)
    S[a, b) = Σ_{y=a}^{b−1} (1+i)^−(y+1)  (each service year's payment, discounted from the run start)

The objective coefficient of a decision (``ed_entity_annual_discounted``) charges each generation's level price for
its service years inside the horizon::

    value = Σ_g (a_cap[g] − a_salv[g])·S[y_on[g], min(y_eol[g], 20))

Before, a reinvest_automatic decision paid the annuity of its first plant for every period from its start
(A(C_1, n)·S[y_on, 20)), whatever its lifetime, salvage value or later invest_cost.

* Constant values, payback_time = lifetime_technical, no salvage: every generation has the price A and the
  generations cover [y_on, 20) without gap or overlap, so the chain charges A·S[y_on, 20) — the endless annuity —
  for any lifetime and any rounding of the ends (L 10: [0,10) [10,20); L 12: 12 → 10, then [10, 20); L 7: 7 → 5,
  [5,10) …; L 2: the one-period rule, [0,5) [5,10) …), and from p2025: A·S[5, 20).
* invest_cost 400 (p2020, p2025) / 300 (p2030, p2035), L 10: built in p2020, A(400 000)·S[0,10) +
  A(300 000)·S[10,20); built in p2025, A(400 000)·S[5,15) + A(300 000)·S[15,20).
* net_salvage_value 200 (every period), L 10: each plant's price is lowered by its salvage credit
  a_salv = 200 000·(1+r)^−10·r/(1 − (1+r)^−10), so the value is (A − a_salv)·S[0, 20).
* payback_time 20, lifetime_technical 40, r = 3 %: the plant's price a_cap = A(C, 20)·G(20)/G(40),
  G(x) = Σ_{k<x} (1+i)^−k (the payback spread evenly over the lifetime); one generation to the horizon end.

A chain reads only its own unit, so the cases are units of their own in a few models (:data:`RUNS`): the net salvage value
stands in one of them only, and in ``falling`` every invest_cost is a map.
"""
from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

from tests.db_utils import b64_map
from tests.engine._unit_db import FLEXTOOL_ROOT, PLANT, RunCache, b64, beside_coal_plant, utf8, write_run_outputs
from tests.engine.test_chain_costs import MEGA, _no_battery_invest, _row
from tests.engine.test_user_constraint_capacity_terms import SINGLE

R = 0.05
I_SOCIAL = 0.05
H = 20
_RUNS = RunCache()


def ann(r: float, n: float) -> float:
    return r / (1.0 - (1.0 + r) ** -n)


def span(a: int, b: int, off: float = 1.0) -> float:
    """S[a, b): the service years a … b−1, each payment off years into its year."""
    return sum((1.0 + I_SOCIAL) ** -(y + off) for y in range(a, min(b, H)))


COST_MAP = b64_map({"p2020": 400.0, "p2025": 400.0, "p2030": 300.0, "p2035": 300.0})
ONLY_P2020 = b64_map({"p2020": 100.0, "p2025": 0.0, "p2030": 0.0, "p2035": 0.0})


def _unit(unit: str, life: float, *, cost=400.0, rate: float = R, method: str = "invest_no_limit", **further) -> list:
    """The values of a unit; *further*: parameters with a number or a packed value."""
    given = {"invest_cost": cost, "discount_rate": rate, "fixed_cost": 0.0, "invest_method": method,
             "lifetime_method": "reinvest_automatic", "lifetime_technical": life, **further}
    return [["unit", unit, param, value if isinstance(value, list) else b64(value)] for param, value in given.items()]


LIVES = {PLANT: 10.0, "life_12": 12.0, "life_7": 7.0, "life_2": 2.0}
#: name: (discount_offset_investment, {unit: its values}).
RUNS = {
    "constant": (1.0, {**{u: dict(life=life) for u, life in LIVES.items()},
                       "scrapped": dict(life=10.0, net_salvage_value=200.0),
                       "payback_20": dict(life=40.0, rate=0.03, payback_time=20.0)}),
    "offset_0": (0.0, {u: dict(life=life) for u, life in LIVES.items()}),
    "falling": (1.0, {PLANT: dict(life=10.0, cost=COST_MAP),
                      "pinned": dict(life=10.0, cost=COST_MAP, method="invest_period", invest_max_period=ONLY_P2020,
                                     invest_min_period=ONLY_P2020)}),
}


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """``solved(run)``: ``(steps, work folder, scenario)`` of a run of :data:`RUNS`, solved once."""
    def get(name: str) -> tuple:
        off, units = RUNS[name]
        ents, vals = beside_coal_plant(units)
        vals += [["model", "flexTool", "social_discount_rate", b64(I_SOCIAL)],
                 ["model", "flexTool", "discount_offset_investment", b64(off)]]
        vals += [row for u, values in units.items() for row in _unit(u, **values)]
        return _RUNS.get(tmp_path_factory, alt=f"rp_{name}", values=vals, entities=ents, base_chain=_no_battery_invest(SINGLE),
                         results=name == "falling")

    return get


def _lumps(run: tuple, unit: str = PLANT) -> dict[str, float]:
    fd = list(run[0].values())[-1].flex_data
    frame = utf8(fd.ed_entity_annual_discounted.frame).filter(pl.col("e") == unit)
    return dict(zip(frame["d"].to_list(), frame["value"].to_list()))


@pytest.mark.solver
@pytest.mark.parametrize("unit", list(LIVES))
def test_constant_chain_charges_the_endless_annuity(solved, unit) -> None:
    a = 400_000.0 * ann(R, LIVES[unit])
    got = _lumps(solved("constant"), unit)
    assert got["p2020"] == pytest.approx(a * span(0, 20), rel=1e-12)
    assert got["p2025"] == pytest.approx(a * span(5, 20), rel=1e-12)


@pytest.mark.solver
@pytest.mark.parametrize("unit", list(LIVES))
def test_constant_chain_at_offset_zero(solved, unit) -> None:
    """Offset 0: every payment at the start of its year, the annuity divided by 1 + r; the chain is still the
    endless annuity.  No unit of this model has a net salvage value."""
    a = 400_000.0 * ann(R, LIVES[unit]) / (1.0 + R)
    got = _lumps(solved("offset_0"), unit)
    assert got["p2020"] == pytest.approx(a * span(0, 20, off=0.0), rel=1e-12)


@pytest.mark.solver
def test_replacement_pays_the_invest_cost_of_its_online_period(solved) -> None:
    a400, a300 = 400_000.0 * ann(R, 10.0), 300_000.0 * ann(R, 10.0)
    got = _lumps(solved("falling"))
    assert got["p2020"] == pytest.approx(a400 * span(0, 10) + a300 * span(10, 20), rel=1e-12)   # 584 173.98
    assert got["p2025"] == pytest.approx(a400 * span(5, 15) + a300 * span(15, 20), rel=1e-12)   # 394 320.48


@pytest.mark.solver
def test_salvage_value_lowers_each_plants_price(solved) -> None:
    a = 400_000.0 * ann(R, 10.0)
    a_salv = 200_000.0 * (1.0 + R) ** -10 * ann(R, 10.0)
    got = _lumps(solved("constant"), "scrapped")
    assert got["p2020"] == pytest.approx((a - a_salv) * span(0, 20), rel=1e-12)   # 447 404.75


@pytest.mark.solver
def test_payback_shorter_than_the_lifetime_is_spread_over_the_lifetime(solved) -> None:
    def g(x: int) -> float:
        return sum((1.0 + I_SOCIAL) ** -k for k in range(x))
    a_cap = 400_000.0 * ann(0.03, 20.0) * g(20) / g(40)
    got = _lumps(solved("constant"), "payback_20")
    assert got["p2020"] == pytest.approx(a_cap * span(0, 20), rel=1e-12)   # 243 347.43


STOCH_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_two_period_invest.json"


@pytest.mark.solver
def test_replacement_inside_a_fan_pays_the_invest_cost_of_its_branch(tmp_path_factory) -> None:
    """``stoch_two_period_invest.json`` ``recourse``: one-year periods p2035, p2040 (run years 0, 1), forecast
    branches high / low from p2035, social_discount_rate 0 (every period's factor 1), offset 0, discount_rate 5 %.
    peaker: reinvest_automatic, lifetime_technical 1 (each period its own plant), invest_cost 1 in p2035 and 3 in
    p2040, the branch high's own 5 in p2040_high.  At offset 0 a one-year plant costs A = C·ann(5 %, 1)/1.05 = C,
    so a decision in a branch's p2035 pays its first plant at 1000 and its replacement at the value of its own
    branch's p2040: high 1000 + 5000 = 6000, low 1000 + 3000 = 4000 (before: 1000 a year for both years, 2000)."""
    cost = b64({"index_type": "str", "index_name": "period",
                "data": [["p2035", 1.0], ["p2040", 3.0], ["p2040_high", 5.0]]}, "map")
    steps, _, _ = _RUNS.get(tmp_path_factory, alt="rp_fan", fixture_json=STOCH_JSON,
                            values=[["unit", "peaker", "lifetime_method", b64("reinvest_automatic", "str")],
                                    ["unit", "peaker", "invest_cost", cost]],
                            base_chain=["init", "base", "stoch", "recourse"])
    fd = steps["stoch_2p_inv"].flex_data
    frame = utf8(fd.ed_entity_annual_discounted.frame).filter(pl.col("e") == "peaker")
    got = dict(zip(frame["d"].to_list(), frame["value"].to_list()))
    assert got["p2035_high"] == pytest.approx(6000.0, rel=1e-12)
    assert got["p2035_low"] == pytest.approx(4000.0, rel=1e-12)
    assert got["p2040_high"] == pytest.approx(5000.0, rel=1e-12)
    assert got["p2040_low"] == pytest.approx(3000.0, rel=1e-12)


def test_warning_names_an_entity_whose_plant_earns_money(coded_log) -> None:
    """A generation priced below 0 a year (its salvage credit above its capital price: a replacement whose period
    has no invest_cost but a net_salvage_value) is named once per run; a priced one is not."""
    from flextool.engine import _behaviour_changes
    from flextool.engine.preprocess.params._cohorts import _cohort_frame
    from flextool.engine.preprocess.params._npv import warn_salvage_above_cost

    def row(e, cohort, a_cap, a_salv):
        return (cohort, e, "generation", "reinvest_automatic", "closest_seam", "p2020", "p2030", 10.0, 0.0, 10.0,
                20.0, None, 20.0, None, a_cap, a_cap, 10.0, 0.05, a_salv, 200_000.0, "invest:p2020", None)

    _behaviour_changes.start_run(None)
    table = _cohort_frame([row("free", "gen:invest:p2020:2", 0.0, 15_900.91),
                           row("priced", "gen:invest:p2020:2", 51_801.83, 15_900.91)])
    warn_salvage_above_cost(table)
    warn_salvage_above_cost(table)
    out = coded_log()
    assert out.count("[W-0527]") == 1 and "('free') [W-0527]" in out and "priced" not in out


@pytest.mark.solver
def test_replacement_is_reported_when_it_comes_online(solved, tmp_path) -> None:
    """100 MW built in p2020 (invest_period, exactly 100 MW there and nothing elsewhere), invest_cost 400 in p2020 /
    p2025 and 300 in p2030 / p2035, L 10: the plant of p2020 serves [0, 10), its replacement (online in p2030 at
    the p2030 invest_cost) [10, 20).  The reported costs follow each plant:

    * the cost lines of the decision (``edl_invest_lines_run``; the solve is the run): investment A(400 000)·S[0,10)
      at p2020 (the first plant comes online), replacement A(300 000)·S[10,20) at p2030 (its replacement);
    * cost_unit_discounted__d investment / replacement (M CUR): 100 · those in p2020 / p2030, 0 elsewhere;
      cost_unit_annualized__d: each event divided by its period's investment factor (S[0,5) / S[10,15))."""
    a400, a300 = 400_000.0 * ann(R, 10.0), 300_000.0 * ann(R, 10.0)
    events = {("investment", "p2020"): a400 * span(0, 10), ("replacement", "p2030"): a300 * span(10, 20)}
    factor = {"p2020": span(0, 5), "p2025": span(5, 10), "p2030": span(10, 15), "p2035": span(15, 20)}

    steps, work, scenario = solved("falling")
    fd = list(steps.values())[-1].flex_data
    rows = fd.edl_invest_lines_run.filter((pl.col("e") == "pinned") & (pl.col("d") == "p2020"))
    assert {(li, d): v for li, d, v in rows.select("line", "d_report", "value").iter_rows()} == pytest.approx(
        events, rel=1e-12)

    write_run_outputs(steps, work, scenario, tmp_path, write_methods=("parquet", "csv"))
    results = {name: pd.read_csv(next(tmp_path.rglob(f"{name}.csv"))) for name in ("cost_unit_discounted__d", "cost_unit_annualized__d")}
    for d in ("p2020", "p2025", "p2030", "p2035"):
        for line in ("investment", "replacement"):
            discounted = _row(results["cost_unit_discounted__d"], d, "pinned")[line] * MEGA
            assert discounted == pytest.approx(100.0 * events.get((line, d), 0.0), rel=1e-7, abs=1e-6), (d, line)
            annualized = _row(results["cost_unit_annualized__d"], d, "pinned")[line] * MEGA
            assert annualized == pytest.approx(100.0 * events.get((line, d), 0.0) / factor[d], rel=1e-7,
                                               abs=1e-6), (d, line)
