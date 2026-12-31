"""Life extension of capacity reaching its end of life (``_extend``, ``_extend.extension_prices``), hand-derived.

Model: ``tests.json``, the single solve over p2020 … p2035 (5-year periods, run years 0, 5, 10, 15, horizon end
20).  A plant like coal_plant: 500 MW existing (age 0, one unit of 500 MW), lifetime_method reinvest_choice, lifetime_technical
L = 10 (the existing cohort serves [0, 10) and ends at the start of p2030), invest_method invest_no_limit,
invest_cost C = 400 CUR/kW, discount_rate r = 5 %, social_discount_rate i = 5 %, discount_offset_investment 1,
fixed_cost 0.  Per MW, v = 1/(1+i), D(t) = v^t, S[a, b) = Σ_{y=a}^{b−1} v^(y+1), ann(n) = r/(1 − (1+r)^−n);
E = 1000·life_extension_cost, L_x = life_extension_years, S = 1000·net_salvage_value::

    a new plant online in p2030:   C·1000·ann(10)·S[10, 20) = C·1000·v^10            (r = i)
    the extension at p2030:        ((E + S_c)·ann(L_x) − S_x·(1+r)^−L_x·ann(L_x))·S[10, min(10 + L_x, 20))

the extension a plant of its own (its cost plus the parent's salvage value it gives up, its own salvage at the
extended end of life, financed at r over L_x years), its yearly price charged for its years in service inside the
horizon.  With r = i and a flat S the extension at p2030 costs E·D(10) + S·(D(10) − D(10 + L_x)) inside the
horizon: the cash flows (E at the start, the parent's salvage S received at the extended end of life instead of at
10).  Values per MW:

* E 200 / 399 / 401 / 450, L_x 10, no salvage: 1000·E·v^10 = 122 782.65 / 244 951.39 / 246 179.21 / 276 260.96
  against a new plant's 400 000·v^10 = 245 565.30: extending pays below E = 400, building above;
* a flat net_salvage_value 200: the new plant costs (C − S·v^10)·v^10 = 170 187.40 and so does the extension at
  E = 200 = C − S (extending gives up the scrap value a new plant would get);
* built at p2020, S 200, E 100: L_x 5: 100 000·v^10 + 200 000·(v^10 − v^15) = 87 970.56; L_x 10: 108 796.08;
* extend at p2030 (L_x 10, E 100, S 200) and retire at p2035: the retirement's coefficient brings the total to the
  5-year extension, 87 970.56; extend and retire at once: E·D(10) = 61 391.33.

The largest flow (``p_flow_upper``, units of 500 MW) holds the capacity that an extension can keep: ``retiring`` 1, 1, then 1 + 100/500 and
1 + 200/500 with its investment limits.  It sizes the shortfall of a reserve: ``failing``, whose loss nothing covers, runs at its 500 MW
in every period and is 500 MW short at 1 CUR/MW.  ``units``, the same plant as 5 units of 100 MW: one of them fails until its end of life; what the
extension keeps from p2030 on is a decision of the solve and fails whole, 500 MW.

Each case is a plant that alone serves a town of 1000 MW (the slack costs 900 CUR/MWh, a MWh of coal power 50), so its
decisions are its own and every cheap extension is taken in full.  The cases stand in four models (:data:`RUNS`): only ``salvage`` has a net salvage value, in ``kept``
no entity can be invested in or retired, so that the extensions are the only decisions on capacity, and in ``never`` no plant has an extension that operates.
"""
from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

from tests.db_utils import b64_map
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import PLANT, RunCache, b64, inactive, utf8, write_run_outputs
from tests.engine.test_chain_costs import MEGA, _no_battery_invest
from tests.engine.test_user_constraint_capacity_terms import SINGLE

R = 0.05
V = 1.0 / 1.05
MW = 500.0
_RUNS = RunCache()


def ann(n: float) -> float:
    return R / (1.0 - (1.0 + R) ** -n)


def span(a: int, b: int) -> float:
    return sum(V ** (y + 1) for y in range(a, b))


MODEL = [["model", "flexTool", "social_discount_rate", b64(R)], ["model", "flexTool", "discount_offset_investment", b64(1.0)]]


def plant_values(name: str, *, cost: float = 200.0, years: float = 10.0, salvage: float | None = None,
                 method: str = "invest_no_limit", lifetime_method: str = "reinvest_choice", extra: dict | None = None) -> list:
    """The values of a plant; *extra*: further parameters of it."""
    given = {"existing": MW, "efficiency": 0.4, "discount_rate": R, "fixed_cost": 0.0, "invest_method": method,
             "lifetime_method": lifetime_method, "lifetime_technical": 10.0, "invest_cost": 400.0, "life_extension_cost": cost,
             "life_extension_years": years, **({} if salvage is None else {"net_salvage_value": salvage}), **(extra or {})}
    return [["unit", name, param, value if isinstance(value, list) else b64(value)] for param, value in given.items()]


def _plant(name: str, **values) -> tuple[list, list]:
    """The entities and values of a plant (:func:`plant_values`) and its town."""
    town = f"{name}_town"
    ents = [["unit", name, None], ["node", town, None], ["unit__inputNode", [name, "coal_market"], None],
            ["unit__outputNode", [name, town], None]]
    return ents, plant_values(name, **values) + [["node", town, param, b64(value)] for param, value in (
        ("node_type", "balance"), ("inflow", -2.0 * MW), ("penalty_up", 900.0), ("penalty_down", 800.0))]


RETIRE_200 = b64_map({"p2020": 0.0, "p2025": 200.0, "p2030": 0.0, "p2035": 0.0})
RUNS = {
    "plain": {**{f"cost_{cost:g}": dict(cost=cost) for cost in (200.0, 399.0, 401.0, 450.0)}, "short": dict(years=5.0),
              "retiring": dict(method="invest_retire_period", extra=dict(
                  retire_min_period=RETIRE_200, retire_max_period=RETIRE_200,
                  invest_max_period=b64_map({"p2020": 0.0, "p2025": 0.0, "p2030": 100.0, "p2035": 100.0}))),
              "one_life": dict(cost=100.0, lifetime_method="no_reinvestment")},
    "kept": {"no_method": dict(cost=100.0, method="not_allowed"), "firm": dict(cost=100.0, method="not_allowed")},
    "salvage": {"tie": dict(salvage=200.0), "moved_5": dict(cost=100.0, years=5.0, salvage=200.0),
                "moved_10": dict(cost=100.0, salvage=200.0), "retired": dict(cost=100.0, salvage=200.0, method="invest_retire_no_limit")},
    "never": {"brief": dict(cost=100.0, years=1.0)},
    "reserve": {"failing": dict(cost=100.0, method="not_allowed"),
                "units": dict(cost=100.0, method="not_allowed", extra={"existing": 5.0, "virtual_unitsize": 100.0,
                                                                               "large_failure_method": "equal_subunit_share"})},
}
#: A capacity margin of 100 MW on the town of ``firm``.
MARGIN = ([["group", "cm", None], ["group__node", ["cm", "firm_town"], None]],
          [["group", "cm", "capacity_margin_method", b64("absolute")], ["group", "cm", "capacity_margin_absolute", b64(100.0)],
           ["group", "cm", "penalty_capacity_margin", b64(1000.0)]])


def _failure(plant: str) -> tuple[list, list]:
    """The loss of *plant* as the only reserve requirement of its town."""
    link, group = ["reserve__upDown__unit__node", ["rs", "up", plant, f"{plant}_town"]], ["reserve__upDown__group", ["rs", "up", f"rg_{plant}"]]
    return ([["group", f"rg_{plant}", None], ["group__node", [f"rg_{plant}", f"{plant}_town"], None], [*group, None], [*link, None]],
            [[*group, "reserve_method", b64("large_failure_only")], [*group, "penalty_reserve", b64(1.0)],
             [*link, "large_failure_ratio", b64(1.0)], [*link, "max_share", b64(0.0)]])


FAILURE = ([["reserve", "rs", None], *_failure("failing")[0], *_failure("units")[0]], [*_failure("failing")[1], *_failure("units")[1]])


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """``solved(run)``: ``(steps, work folder, scenario)`` of a run of :data:`RUNS`, solved once."""
    def get(name: str) -> tuple:
        ents, vals = {"kept": MARGIN, "reserve": FAILURE}.get(name, ([], []))
        # The fixture's coal_plant may invest (reinvest_automatic): in ``kept`` it is left out.
        vals = MODEL + vals + ([inactive("unit", PLANT)] if name == "kept" else [])
        for plant, values in RUNS[name].items():
            more = _plant(plant, **values)
            ents, vals = ents + more[0], vals + more[1]
        return _RUNS.get(tmp_path_factory, alt=f"le_{name}", values=vals, entities=ents, base_chain=_no_battery_invest(SINGLE),
                         results=name == "kept")

    return get


def _last(run: tuple):
    return list(run[0].values())[-1]


def _param(param, plant: str, keys=("cohort", "d")) -> dict:
    frame = utf8(param.frame).filter(pl.col("e") == plant)
    return {tuple(row[:-1]): row[-1] for row in frame.select(*keys, "value").iter_rows()}


def _solution(step, var: str, plant: str, keys=("cohort", "d")) -> dict:
    sol = step.solution
    if var not in sol._vars:
        return {}
    frame = utf8(sol.value(var)).filter(pl.col("p") == plant)
    return {tuple(row[:-1]): row[-1] for row in frame.select(*keys, "value").iter_rows()}


@pytest.mark.solver
@pytest.mark.parametrize("cost, want, extends", [(200.0, 122_782.65, True), (399.0, 244_951.39, True),
                                                 (401.0, 246_179.21, False), (450.0, 276_260.96, False)])
def test_extension_against_a_new_build(solved, cost, want, extends) -> None:
    """The existing cohort ends at p2030: extending it for 10 years costs 1000·E·v^10, a new plant 400 000·v^10."""
    build = 400_000.0 * ann(10.0) * span(10, 20)
    assert build == pytest.approx(400_000.0 * V ** 10, rel=1e-12) == pytest.approx(245_565.30, abs=0.01)
    extension = 1000.0 * cost * ann(10.0) * span(10, 20)
    assert extension == pytest.approx(want, abs=0.01)
    step, plant = _last(solved("plain")), f"cost_{cost:g}"
    assert _param(step.flex_data.cd_extend_cost, plant)[("existing:p2020", "p2030")] == pytest.approx(extension, rel=1e-12)
    assert _param(step.flex_data.ed_entity_annual_discounted, plant, ("d",))[("p2030",)] == pytest.approx(build, rel=1e-12)
    extended = _solution(step, "v_extend_p", plant).get(("existing:p2020", "p2030"), 0.0) * MW
    assert extended == pytest.approx(MW if extends else 0.0, abs=1e-6)


@pytest.mark.solver
def test_break_even_with_salvage_is_invest_cost_less_salvage(solved) -> None:
    """A flat net_salvage_value 200: the extension at E = 200 costs what a new plant does, 170 187.40 per MW."""
    s = 200_000.0
    build = (400_000.0 - s * 1.05 ** -10) * ann(10.0) * span(10, 20)
    extension = ((200_000.0 + s) - s * 1.05 ** -10) * ann(10.0) * span(10, 20)
    assert build == pytest.approx(extension, rel=1e-12) == pytest.approx(170_187.40, abs=0.01)
    step, plant = _last(solved("salvage")), "tie"
    assert _param(step.flex_data.cd_extend_cost, plant)[("existing:p2020", "p2030")] == pytest.approx(extension, rel=1e-12)
    assert _param(step.flex_data.ed_entity_annual_discounted, plant, ("d",))[("p2030",)] == pytest.approx(build, rel=1e-12)


@pytest.mark.solver
@pytest.mark.parametrize("years, want", [(5.0, 87_970.56), (10.0, 108_796.08)])
def test_the_salvage_moves_to_the_extended_end_of_life(solved, years, want) -> None:
    """A plant built at p2020 (lifetime 10) extended at p2030 by E 100 with a flat salvage value 200: the extension
    costs E·D(10) + S·(D(10) − D(10 + L_x)), the parent's salvage received at the extended end of life."""
    s = 200_000.0
    end = int(10 + years)
    cash = 100_000.0 * V ** 10 + s * (V ** 10 - V ** end)
    contract = ((100_000.0 + s) - s * 1.05 ** -years) * ann(years) * span(10, end)
    assert contract == pytest.approx(cash, rel=1e-12) == pytest.approx(want, abs=0.01)
    step, plant = _last(solved("salvage")), f"moved_{years:g}"
    got = _param(step.flex_data.cd_extend_cost, plant)
    assert got[("invest:p2020", "p2030")] == pytest.approx(cash, rel=1e-12)
    prices = (step.flex_data.cohort.filter((pl.col("e").cast(pl.Utf8) == plant) & (pl.col("cohort") == "extend:p2030:invest:p2020"))
              .select("y_on", "y_eol", "n_pay", "r_loan", "nsv_eol").row(0))
    assert prices == pytest.approx((10.0, end, years, R, s))


@pytest.mark.solver
def test_extend_then_retire_is_the_shorter_extension(solved) -> None:
    """Extend the built plant at p2030 for 10 years (E 100, S 200) and retire the extension at p2035: the
    extension's cost plus its retirement's is the 5-year extension, 87 970.56; retiring at once costs E·D(10)."""
    step, plant = _last(solved("salvage")), "retired"
    extension = _param(step.flex_data.cd_extend_cost, plant)[("invest:p2020", "p2030")]
    retire = _param(step.flex_data.cd_divest_built_cost, plant)
    later = extension + retire[("extend:p2030:invest:p2020", "p2035")]
    now = extension + retire[("extend:p2030:invest:p2020", "p2030")]
    assert later == pytest.approx(100_000.0 * V ** 10 + 200_000.0 * (V ** 10 - V ** 15), rel=1e-12)
    assert later == pytest.approx(87_970.56, abs=0.01)
    assert now == pytest.approx(100_000.0 * V ** 10, rel=1e-12) == pytest.approx(61_391.33, abs=0.01)


@pytest.mark.solver
def test_only_what_is_still_in_service_is_extended(solved) -> None:
    """200 of the 500 MW existing are retired at p2025 (retire_min_period): at most the 300 MW left in service at the
    end of life are extended, and the cheap extension takes all of them: with 100 MW built in p2030 and in p2035 at the most it never has the
    1000 MW that its town needs."""
    step, plant = _last(solved("plain")), "retiring"
    assert _solution(step, "v_divest_p", plant, ("d",)).get(("p2025",), 0.0) * MW == pytest.approx(200.0, abs=1e-6)
    assert _solution(step, "v_extend_p", plant)[("existing:p2020", "p2030")] * MW == pytest.approx(300.0, abs=1e-6)


@pytest.mark.solver
def test_an_extension_is_never_extended(solved) -> None:
    """A 5-year extension at p2030 ends at p2035, a period start: it has no option of its own there (nor has any
    extension), only the cohorts that end their life there (the investment of p2025)."""
    step, plant = _last(solved("plain")), "short"
    options = utf8(step.flex_data.cd_extend).filter(pl.col("e") == plant).select("cohort", "d").rows()
    assert sorted(options) == [("existing:p2020", "p2030"), ("invest:p2020", "p2030"), ("invest:p2025", "p2035")]


@pytest.mark.solver
def test_extension_without_an_invest_method_is_reported_as_an_extension(solved, tmp_path) -> None:
    """invest_method not_allowed (no investment, no retirement): the existing 500 MW are still extended at p2030 (E 100,
    10 years, the plant's only way to keep producing), and the extension's cost is reported as the extension of
    p2030, the period it starts in: 500 · 100 000·v^10 = 30.695663 M CUR (discounted; no salvage value, so no
    salvage extended), and annualized that event divided by p2030's investment factor S[10, 15).  No entity of the model
    can be invested in or retired."""
    run, plant = solved("kept"), "no_method"
    step = _last(run)
    assert step.flex_data.ed_invest_set is None and step.flex_data.ed_divest_set is None
    assert _solution(step, "v_extend_p", plant)[("existing:p2020", "p2030")] * MW == pytest.approx(MW, abs=1e-6)
    assert not _solution(step, "v_invest_p", plant, ("d",))
    write_run_outputs(*run, tmp_path, write_methods=("parquet", "csv"))
    discounted, yearly = (pd.read_csv(next(tmp_path.rglob(f"cost_unit_{kind}__d.csv"))) for kind in ("discounted", "annualized"))
    event = MW * 100_000.0 * V ** 10
    assert event / MEGA == pytest.approx(30.695663, abs=1e-6)
    # The objective charges it, per unit of 500 MW.
    (_lower, _upper, cost) = lp_by_name(step)[1][f"v_extend_p[{plant},existing:p2020,p2030]"]
    assert cost == pytest.approx(event, rel=1e-12)
    for d in ("p2020", "p2025", "p2030", "p2035"):
        row = discounted[(discounted["unit"] == plant) & (discounted["period"] == d)].iloc[0]
        want = event if d == "p2030" else 0.0
        assert row["extension"] * MEGA == pytest.approx(want, rel=1e-7, abs=1e-6), d
        assert row["investment"] == pytest.approx(0.0, abs=1e-12), d
        assert row["salvage"] == pytest.approx(0.0, abs=1e-12), d
        row = yearly[(yearly["unit"] == plant) & (yearly["period"] == d)].iloc[0]
        assert row["extension"] * MEGA == pytest.approx(want / span(10, 15), rel=1e-7, abs=1e-6), d


@pytest.mark.solver
def test_no_reinvestment_capacity_is_kept_by_an_extension(solved) -> None:
    """lifetime_method no_reinvestment: investment is open only in the first lifetime (p2020, p2025); at p2030 the
    existing 500 MW can still be extended, the only way to keep them, and the cheap extension (E 100) takes all."""
    step, plant = _last(solved("plain")), "one_life"
    invest = _solution(step, "v_invest_p", plant, ("d",))
    assert ("p2030",) not in invest and ("p2035",) not in invest
    assert _solution(step, "v_extend_p", plant)[("existing:p2020", "p2030")] * MW == pytest.approx(MW, abs=1e-6)


@pytest.mark.solver
def test_extension_that_rounds_to_no_period_is_not_offered(solved, coded_log) -> None:
    """life_extension_years 1 on 5-year periods: closest_seam rounds the extended end of life (11) back to 10, the
    extension's own start; it would never operate, so it has no column, and a warning names the entity."""
    step, plant = _last(solved("never")), "brief"
    assert step.flex_data.cd_extend is None
    printed = coded_log()
    assert f"Warning: life extensions would never operate (end of life at start) ('{plant}') [W-0523]" in printed
    assert (f"W-0523 {plant}: the life extensions starting in p2030, p2035 (life_extension_years 1 years, "
            "end_of_life_method closest_seam)") in printed


@pytest.mark.solver
def test_capacity_margin_report_counts_the_extended_capacity(solved) -> None:
    """invest_method not_allowed: the existing 500 MW of the plant end at p2030 and are extended (E 100, 10 years),
    so the plant still holds 500 MW of firm capacity in p2030 and p2035.  A capacity margin of 100 MW on its town: the
    report's firm row of the plant is that 500 MW (κ 1, the plant fully available) in every period, and at the binding
    step counted + shortfall = requirement (the report agrees with the LP's own slack)."""
    from flextool.engine.output._capacity_margin import capacity_margin_report

    step, plant = _last(solved("kept")), "firm"
    assert _solution(step, "v_extend_p", plant)[("existing:p2020", "p2030")] * MW == pytest.approx(MW, abs=1e-6)
    summary, entity = capacity_margin_report(step.flex_data, step.solution)
    firm = entity.filter((pl.col("entity") == plant) & (pl.col("class") == "firm"))
    assert dict(firm.select("period", "value").rows()) == {
        d: pytest.approx(MW, rel=1e-9) for d in ("p2020", "p2025", "p2030", "p2035")}
    for row in summary.filter(pl.col("group") == "cm").iter_rows(named=True):
        assert row["counted"] + row["shortfall"] >= row["requirement"] - 1e-6, row["period"]
        assert row["shortfall"] == pytest.approx(max(0.0, row["requirement"] - row["counted"]), abs=1e-6), \
            row["period"]


@pytest.mark.solver
def test_the_largest_flow_holds_the_capacity_an_extension_keeps(solved) -> None:
    upper = utf8(_last(solved("plain")).flex_data.p_flow_upper.frame.lazy().collect()).filter(
        (pl.col("p") == "retiring") & (pl.col("sink") == "retiring_town"))
    assert dict(upper.group_by("d").agg(pl.col("value").max()).iter_rows()) == {
        "p2020": pytest.approx(1.0), "p2025": pytest.approx(1.0), "p2030": pytest.approx(1.2), "p2035": pytest.approx(1.4)}


@pytest.mark.solver
def test_an_extended_plant_runs_beside_a_reserve_that_nothing_covers(solved) -> None:
    from flextool.engine.output._reserve_report import reserve_requirement_report

    step = _last(solved("reserve"))
    flow = utf8(step.solution.value("v_flow")).filter((pl.col("p") == "failing") & (pl.col("sink") == "failing_town"))
    by_period = dict(flow.group_by("d").agg(pl.col("value").min() * MW).iter_rows())
    assert by_period == {d: pytest.approx(500.0) for d in ("p2020", "p2025", "p2030", "p2035")}
    summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    whole, units = (summary.filter(pl.col("node_group") == f"rg_{plant}") for plant in ("failing", "units"))
    assert violations.height == 0 and whole["shortfall"].to_list() == [pytest.approx(500.0)] * whole.height
    assert dict(units.select("period", "shortfall").unique().iter_rows()) == {
        "p2020": pytest.approx(100.0), "p2025": pytest.approx(100.0), "p2030": pytest.approx(500.0), "p2035": pytest.approx(500.0)}
