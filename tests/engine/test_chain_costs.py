"""Reported costs of chained solves: discount factors and investment lumps from the start of the run.

Fixture ``tests.json`` (built from JSON).  ``model.social_discount_rate`` r = 0.04 (alternative
``invest_solveSequence_5weeks``), ``discount_offset_operations`` 0.5 and ``discount_offset_investment`` 0 (the
defaults), four periods p2020 … p2035 of 5 years each, so the run years are Y = 0, 5, 10, 15 and the horizon ends at
20.  Hand derivation of the factors (``_run_costs`` "Run-level fields of the reported costs")::

    F_ops(d) = Σ_{y=0..4} 1.04^-(Y_d + y + 0.5)        F_inv(d) = Σ_{y=0..4} 1.04^-(Y_d + y)

coal_plant: invest_cost 400 CUR/kW, discount_rate 0.05, lifetime 30 (longer than the run), no lifetime_method
(reinvest_automatic: the operating window of a decision is every run period from its start of operation on),
fixed_cost 100 CUR/kW/yr.  Annuity A = 400 · 1000 · 0.05 / (1 − 1.05^−30) / 1.05 CUR/MW/yr (paid at the start of
each year, offset 0: the year-end annuity divided by 1 + discount_rate).  So, for a decision in d with
start of operation c(d)::

    lump_invest[d] = A · Σ_{d' ≥ c(d)} F_inv(d')

The chain ``invest_solveSequence_5weeks`` (y2020 … y2035: each solve holds its own period and the next one) gets
these values in every solve, and each solve's own factors (the objective's) are those of its periods: every solve
discounts from the start of the run (item 242).

The runs are shared (:data:`RUNS`): ``built_*`` with coal_plant and lead_plant, which build a given capacity without and
with a construction lead time, ``retired_*`` with coal_plant and short_plant, which retire a part of their existing
capacity, each as a chain, one solve and a nested pair of solves.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from tests._support.coded_warnings import capture_coded
from tests.db_utils import b64_map, new_db
from tests.engine._unit_db import FLEXTOOL_ROOT, b64, make_db, run, utf8
from tests.engine.test_user_constraint_capacity_terms import CHAIN, PLANT, SINGLE
from flextool.engine.preprocess.params._cost_lines import TABLE_LINES
from flextool.update_flextool.db_handle import open_database_mapping

PERIODS = ["p2020", "p2025", "p2030", "p2035"]
YEARS = {"p2020": 0.0, "p2025": 5.0, "p2030": 10.0, "p2035": 15.0}


def _f(d: str, offset: float) -> float:
    return sum(1.04 ** -(YEARS[d] + y + offset) for y in range(5))


F_OPS = {d: _f(d, 0.5) for d in PERIODS}
F_INV = {d: _f(d, 0.0) for d in PERIODS}
#: The annuity, paid at the start of each year (``discount_offset_investment`` 0): the year-end annuity / 1.05.
ANNUITY = 400.0 * 1000.0 * 0.05 / (1.0 - 1.05 ** -30) / 1.05
FIXED = 100.0 * 1000.0


def _later(d: str) -> list[str]:
    return PERIODS[PERIODS.index(d):]


def _d(param) -> dict[str, float]:
    frame = utf8(param.frame)
    return dict(zip(frame["d"].to_list(), frame["value"].to_list()))


def _ed(param, entity: str = PLANT) -> dict[str, float]:
    frame = utf8(param.frame).filter(pl.col("e") == entity)
    return dict(zip(frame["d"].to_list(), frame["value"].to_list()))


def _steps(tmp_path_factory, alt: str, values: list, chain: list[str]) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain)
    return run(tmp_path_factory, url, scen)


def _assert_run_factors(fd) -> None:
    op, inv = _d(fd.p_inflation_op_run), _d(fd.p_inflation_inv_run)
    assert sorted(op) == PERIODS and sorted(inv) == PERIODS
    for d in PERIODS:
        assert op[d] == pytest.approx(F_OPS[d], rel=1e-12), d
        assert inv[d] == pytest.approx(F_INV[d], rel=1e-12), d


def test_chain_reports_from_the_start_of_the_run(solved) -> None:
    """Every solve of the chain gets the factors of all four run periods from the start of the run, and the
    lumps of its decisions over the operating window up to the end of the run (p2035), not only over its own two
    periods; the solve's own factors (the objective's) are the run factors of its periods: every solve discounts
    from the start of the run (before, they restarted at the solve's first period)."""
    steps = solved("chain").steps
    assert list(steps) == ["y2020_5week", "y2025_5week", "y2030_5week", "y2035_5week"]
    for k, (name, step) in enumerate(steps.items()):
        fd = step.flex_data
        own = PERIODS[k:k + 2]
        _assert_run_factors(fd)
        # The objective's factors: discounted from the start of the run, as the reported costs.
        assert _d(fd.p_inflation_op) == pytest.approx({d: F_OPS[d] for d in own}, rel=1e-12), name
        lines = fd.edl_invest_lines_run.filter(pl.col("e") == PLANT)
        assert {(a, li, b): v for a, li, b, v in lines.select("d", "line", "d_report", "value").iter_rows()} == \
            pytest.approx({(d, "investment", d): ANNUITY * sum(F_INV[x] for x in _later(d)) for d in own},
                          rel=1e-12), name
        assert _ed(fd.ed_entity_annual_discounted_run) == pytest.approx(
            {d: ANNUITY * sum(F_INV[x] for x in _later(d)) for d in own}, rel=1e-12), name


def test_lead_time_window_starts_at_start_of_operation(solved) -> None:
    """lead_plant with a 5-year construction lead time: the y2020 solve offers only the p2020 decision, which
    starts to operate in p2025.  It operates in p2025 … p2035 and its lump equals that of a p2025 decision
    without a lead time (same operating years, same invest cost)."""
    fd = solved("built_chain").steps["y2020_5week"].flex_data
    _assert_run_factors(fd)
    offered = fd.ed_invest_set.filter(pl.col("e").cast(pl.Utf8) == LEAD)
    assert offered["d"].cast(pl.Utf8).to_list() == ["p2020"]
    assert _ed(fd.ed_entity_annual_discounted_run, LEAD)["p2020"] == pytest.approx(
        BUILT[LEAD].annuity * sum(F_INV[x] for x in _later("p2025")), rel=1e-12)


def _assert_run_is_solve(fd) -> None:
    assert fd.p_inflation_op_run is fd.p_inflation_op
    assert fd.ed_entity_annual_discounted_run is fd.ed_entity_annual_discounted


def test_single_solve_run_fields_are_its_own(solved) -> None:
    """One solve over the whole run: the run fields ARE the solve's fields (the reported costs do not change),
    and the investment factor and lumps are those of the solve."""
    (fd,) = [s.flex_data for s in solved("built_single").steps.values()]
    _assert_run_is_solve(fd)
    _assert_run_factors(fd)
    lump = _ed(fd.ed_entity_annual_discounted_run)
    assert lump == pytest.approx({d: ANNUITY * sum(F_INV[x] for x in _later(d)) for d in PERIODS}, rel=1e-12)


ROLLING = ["init", "west", "coal"]
#: y2020_2day_dispatch as a rolling solve: 24 h windows, 12 h jumps.
ROLLING_VALUES = [["solve", "y2020_2day_dispatch", "solve_mode", b64("rolling_window", "str")],
                  ["solve", "y2020_2day_dispatch", "rolling_solve_horizon", b64(24.0, "float")],
                  ["solve", "y2020_2day_dispatch", "rolling_solve_jump", b64(12.0, "float")]]


def _rolling(periods: dict[str, str]) -> list:
    return ROLLING_VALUES + [
        ["model", "flexTool", "social_discount_rate", b64(0.04, "float")],
        ["solve", "y2020_2day_dispatch", "period_timeset", b64_map(periods)],
        ["solve", "y2020_2day_dispatch", "realized_periods", _array(list(periods))],
        ["solve", "y2020_2day_dispatch", "years_represented", b64_map({d: 5.0 for d in periods})]]


def test_rolls_of_one_period_use_their_own_factors(tmp_path_factory) -> None:
    """A rolling solve over p2020 alone: every roll holds the whole run, so its run factors are its own."""
    steps = _steps(tmp_path_factory, "roll_one_period", _rolling({"p2020": "2day"}), ROLLING)
    assert len(steps) > 1
    for name, step in steps.items():
        fd = step.flex_data
        _assert_run_is_solve(fd)
        assert _d(fd.p_inflation_op_run) == pytest.approx({"p2020": F_OPS["p2020"]}, rel=1e-12), name
        assert _d(fd.p_inflation_inv_run) == pytest.approx({"p2020": F_INV["p2020"]}, rel=1e-12), name


def test_rolls_across_a_period_boundary_discount_from_the_run_start(solved) -> None:
    """A rolling solve over p2020 and p2025: every roll, also one that holds only p2025, gets the factors of both
    run periods from the start of the run; a roll's own factor (the rolling solve's, which starts the run) is the
    same for the periods it holds."""
    steps = solved("rolls").steps
    late = 0
    for name, step in steps.items():
        fd = step.flex_data
        run_op = _d(fd.p_inflation_op_run)
        assert run_op == pytest.approx({d: F_OPS[d] for d in ("p2020", "p2025")}, rel=1e-12), name
        assert _d(fd.p_inflation_inv_run) == pytest.approx({d: F_INV[d] for d in ("p2020", "p2025")},
                                                            rel=1e-12), name
        own = _d(fd.p_inflation_op)
        assert own == pytest.approx({d: run_op[d] for d in own}, rel=1e-12), name
        late += list(own) == ["p2025"]
    assert late > 0, "no roll holds p2025 alone"


def test_run_window_keeps_the_fan_lineage() -> None:
    """The run walk of a stochastic fan counts each calendar period once along a lineage: a decision in the
    branch period p2035_high operates in p2035_high and p2040_high, not in the other branch's p2040_low; a period
    of the run outside the solve (p2045) is in every window; the bounded window stops at the end of the
    lifetime (yr 0 + 10)."""
    from flextool.engine.preprocess.params._run_costs import _run_window

    yr = {"p2035_high": 0.0, "p2035_low": 0.0, "p2040_high": 5.0, "p2040_low": 5.0, "p2045": 10.0}
    in_use = ["p2035_high", "p2035_low", "p2040_high", "p2040_low"]
    lineage = pl.DataFrame({"d": ["p2035_high", "p2035_high", "p2035_low", "p2035_low"],
                            "d_other": ["p2035_high", "p2040_high", "p2035_low", "p2040_low"]})
    anchors = pl.DataFrame({"e": ["u", "u"], "d": ["p2035_high", "p2035_high"], "kind": ["unbounded", "bounded"],
                            "yr_avail": [0.0, 0.0], "life": [0.0, 10.0]})
    walk = _run_window(anchors, yr, lineage, in_use)
    got = {k: sorted(walk.filter(pl.col("kind") == k)["d_all"].to_list()) for k in ("unbounded", "bounded")}
    assert got == {"unbounded": ["p2035_high", "p2040_high", "p2045"], "bounded": ["p2035_high", "p2040_high"]}


# ---------------------------------------------------------------------------
# Reported costs of chained solves (the written results)
# ---------------------------------------------------------------------------
#
# The probe of the design: coal_plant pinned to 100 MW coming online in p2025 and 50 MW in p2030 (``_values`` of
# ``test_construction_lead_time_limits``; L = construction lead time), the battery without investment, so that
# the chain and the single solve decide and dispatch alike.  The chain must then report what the single solve
# reports: the same costs per period, discounted from the start of the run, each counted once.

COST_STEMS = ("cost_unit_discounted__d", "cost_unit_annualized__d", "cost_connection_discounted__d",
              "cost_connection_annualized__d", "cost_node_discounted__d", "cost_node_annualized__d",
              "annualized_costs__d", "costs_discounted", "group_CO2_price_annual__d")
MEGA = 1.0e6
NOTICE_ID = "chained_solve_costs_from_run_start"
NOTICE_MARKER = f"flextool_behaviour_change:{NOTICE_ID}"


def _no_battery_invest(chain: list[str]) -> list[str]:
    return [a for a in chain if a != "battery_invest"]


def _results(tmp_path_factory, alt: str, values: list, chain: list[str], *, entities: list | None = None,
             fixture_json=None) -> dict[str, pd.DataFrame]:
    """Run the scenario and write its CSV results: ``{csv stem: frame}`` of the cost results present."""
    return _solve_case(tmp_path_factory, alt, values, chain, entities=entities, fixture_json=fixture_json).costs()


def _write_csv(tmp_path_factory, alt: str, values: list, chain: list[str], *, entities: list | None = None,
               fixture_json=None) -> Path:
    """Run the scenario and write its CSV results; return the CSV folder."""
    return _solve_case(tmp_path_factory, alt, values, chain, entities=entities, fixture_json=fixture_json).out


@dataclass
class Solved:
    """A solved case: its steps, the folder of its CSV results and the texts of the run-start notice it gave."""
    steps: dict
    out: Path
    notices: list[str]

    def costs(self) -> dict[str, pd.DataFrame]:
        """``{csv stem: frame}`` of the cost results present."""
        return {stem: pd.read_csv(self.out / f"{stem}.csv") for stem in COST_STEMS if (self.out / f"{stem}.csv").exists()}


def _solve_case(tmp_path_factory, alt: str, values: list, chain: list[str], *, entities: list | None = None,
                fixture_json=None, marker: bool = False, notice: str = NOTICE_ID,
                keep_solutions: bool = False) -> Solved:
    """Run the scenario and write its CSV results.  *marker*: the database was upgraded (the run-start *notice*);
    *keep_solutions*: every step keeps its FlexData, not only the last.  Keep ``csv_dump=True``: the comparisons of a
    chain with a single solve then also hold that a dump changes nothing the later solves read."""
    from flextool.engine import run_chain_from_db
    from flextool.engine._behaviour_changes import BEHAVIOUR_CHANGES
    from flextool.process_outputs.write_outputs import write_outputs

    kw = {} if fixture_json is None else {"fixture_json": fixture_json}
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain, entities=entities, **kw)
    if marker:
        with open_database_mapping(url) as db:
            db.add_item("metadata", name=f"flextool_behaviour_change:{notice}", value="77")
            db.commit_session("behaviour-change marker")
    work = tmp_path_factory.mktemp(f"{alt}_w")
    with capture_coded() as log:
        steps = run_chain_from_db(url, scenario_name=scen, work_folder=work, csv_dump=True,
                                  keep_solutions=keep_solutions)
    assert steps and all(s.optimal for s in steps.values())
    last = next(reversed(list(steps.values())))
    write_outputs(scenario_name=scen, output_location=str(work), subdir=scen, write_methods=["csv"],
                  flex_data=last.flex_data, solution=last.solution, solve_name=last.solve_name,
                  flex_data_provider=getattr(last, "flex_data_provider", None),
                  raw_output_dir=str(work / "output_raw"))
    summary = BEHAVIOUR_CHANGES[notice].summary
    return Solved(steps, work / "output_csv" / scen,
                  [text for call in log.calls for text in call.details.values() if summary in text])


def _without_solve(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` without its solve column and without rows of zeros (an entity without costs in a period)."""
    keys = [c for c in ("period", "unit", "connection", "node", "category") if c in frame.columns]
    frame = frame.drop(columns=[c for c in ("solve",) if c in frame.columns])
    numeric = [c for c in frame.columns if c not in keys]
    frame = frame[frame[numeric].fillna(0.0).ne(0.0).any(axis=1)]
    return frame.sort_values(keys).reset_index(drop=True)


def _assert_same_results(case: dict[str, pd.DataFrame], twin: dict[str, pd.DataFrame]) -> None:
    """Every cost result of ``case`` equals its ``twin`` (per period and entity; the solve column aside)."""
    assert sorted(case) == sorted(twin)
    for stem in case:
        got, want = _without_solve(case[stem]), _without_solve(twin[stem])
        assert list(got.columns) == list(want.columns), stem
        keys = [c for c in got.columns if not pd.api.types.is_numeric_dtype(got[c])]
        assert got[keys].equals(want[keys]), stem
        for col in got.columns:
            if col not in keys:
                assert got[col].to_numpy() == pytest.approx(want[col].to_numpy(), rel=1e-9, abs=1e-9,
                                                            nan_ok=True), (stem, col)


def _row(frame: pd.DataFrame, period: str, unit: str = PLANT) -> pd.Series:
    rows = frame[(frame["period"] == period) & (frame["unit"] == unit)]
    assert len(rows) == 1, (period, unit)
    return rows.iloc[0]


def _array(values: list[str]) -> list:
    return b64({"value_type": "str", "data": values, "index_name": "period"}, "array")


def _solves(names: list[str]) -> list:
    return [["model", "flexTool", "solves",
             b64({"value_type": "str", "data": names, "index_name": "sequence_index"}, "array")]]


def _solve(name: str, periods: list[str], **lists: list[str]) -> list:
    rows = [["solve", name, "solve_mode", b64("single_solve", "str")],
            ["solve", name, "period_timeset", b64_map(dict.fromkeys(periods, "5weeks"))],
            ["solve", name, "years_represented", b64_map(dict.fromkeys(periods, 5.0))]]
    return rows + [["solve", name, param, _array(items)] for param, items in lists.items()]


@dataclass(frozen=True)
class Plant:
    """A plant at west of the shared cases (MW, CUR/kW, CUR/kW/yr, years): it builds *build* MW, by the period it starts to
    operate in, or retires *retire* MW in p2025."""
    existing: float
    invest_cost: float
    fixed_cost: float
    efficiency: float           # one of its own, so that the dispatch is unique
    lifetime: float = 30.0
    lead: float = 0.0
    salvage: float = 0.0
    build: dict[str, float] = field(default_factory=dict)
    retire: float = 0.0

    @property
    def annuity(self) -> float:
        """CUR/MW/yr, paid at the start of each year."""
        return self.invest_cost * 1000.0 * 0.05 / (1.0 - 1.05 ** -self.lifetime) / 1.05


LEAD, SHORT = "lead_plant", "short_plant"
#: coal_plant (the fixture's costs) builds without a lead time, lead_plant with one of 5 years: its decisions of p2020 and
#: p2025 start to operate in p2025 and p2030.
BUILT = {PLANT: Plant(500.0, 400.0, 100.0, 0.4, build={"p2025": 100.0, "p2030": 50.0}),
         LEAD: Plant(0.0, 450.0, 120.0, 0.35, lead=5.0, build={"p2025": 80.0, "p2030": 30.0})}
#: One plant outlives the horizon, the other is replaced within it.
RETIRED = {PLANT: Plant(500.0, 400.0, 100.0, 0.4, salvage=200.0, retire=100.0),
           SHORT: Plant(300.0, 450.0, 120.0, 0.35, lifetime=10.0, salvage=250.0, retire=60.0)}


def _plants(plants: dict[str, Plant]) -> tuple[list, list]:
    """The entities and values of *plants* (coal_plant is the fixture's)."""
    ents, vals = [], []
    for u, p in plants.items():
        if u != PLANT:
            ents += [["unit", u, None], ["unit__inputNode", [u, "coal_market"], None], ["unit__outputNode", [u, "west"], None]]
            vals += [["unit", u, param, b64(v, "float")] for param, v in (
                ("efficiency", p.efficiency), ("existing", p.existing), ("discount_rate", 0.05), ("invest_cost", p.invest_cost),
                ("fixed_cost", p.fixed_cost))]
        vals += [["unit", u, "lifetime_technical", b64(p.lifetime, "float")],
                 ["unit", u, "lifetime_method", b64("reinvest_automatic", "str")]]   # the default before data version 86
        if p.retire:
            pins = b64_map({d: (p.retire if d == "p2025" else 0.0) for d in PERIODS})
            vals += [["unit", u, "invest_method", b64("retire_period", "str")], ["unit", u, "retire_min_period", pins],
                     ["unit", u, "retire_max_period", pins], ["unit", u, "net_salvage_value", b64(p.salvage, "float")]]
        else:
            pins = b64_map({d: p.build.get(d, 0.0) for d in PERIODS})
            vals += [["unit", u, "invest_method", b64("invest_period", "str")], ["unit", u, "invest_min_period", pins],
                     ["unit", u, "invest_max_period", pins], ["unit", u, "construction_lead_time", b64(p.lead, "float")]]
    return ents, vals


#: An investment solve that realizes the decisions of p2020 … p2035 (no dispatch), then a dispatch solve on that capacity.
NESTED = (_solves(["cc_invest", "cc_dispatch"])
          + _solve("cc_invest", PERIODS, invest_periods=PERIODS, realized_invest_periods=PERIODS)
          + _solve("cc_dispatch", PERIODS, realized_periods=PERIODS))
#: The chain without its last solve holds p2035 as an unrealized look-ahead; the single solve that realizes the same.
LOOK_AHEAD_CHAIN = _solves(["y2020_5week", "y2025_5week", "y2030_5week"])
LOOK_AHEAD_SINGLE = [["solve", "y2020_2035_5week", param, _array(PERIODS[:3])]
                     for param in ("realized_periods", "realized_invest_periods")]


def _runs() -> dict[str, dict]:
    chain, single = _no_battery_invest(CHAIN), _no_battery_invest(SINGLE)
    solves = [["solve", "cc_invest", None], ["solve", "cc_dispatch", None]]
    fixed = [["unit", PLANT, "fixed_cost", b64(100.0, "float")]]
    rolls = _rolling({"p2020": "2day", "p2025": "2day"})
    runs = {"chain": dict(values=[], chain=chain, marker=True, keep_solutions=True),
            "rolls": dict(values=rolls + fixed, chain=ROLLING, keep_solutions=True),
            "no_rolls": dict(values=[v for v in rolls if v not in ROLLING_VALUES] + fixed, chain=ROLLING)}
    for name, plants, alternatives in (("built", BUILT, ["co2_limit"]), ("retired", RETIRED, [])):
        ents, vals = _plants(plants)
        runs |= {f"{name}_chain": dict(values=vals, chain=chain + alternatives, entities=ents, keep_solutions=name == "built"),
                 f"{name}_single": dict(values=vals, chain=single + alternatives, entities=ents, marker=True),
                 f"{name}_nested": dict(values=vals + NESTED, chain=chain + alternatives, entities=ents + solves, marker=True)}
    ents, vals = _plants(BUILT)
    return runs | {"built_look_ahead_chain": dict(values=vals + LOOK_AHEAD_CHAIN, chain=chain, entities=ents),
                   "built_look_ahead_single": dict(values=vals + LOOK_AHEAD_SINGLE, chain=single, entities=ents)}


#: name: the run (:func:`_solve_case`); each is solved when a test first asks for it.
RUNS = _runs()


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    got: dict[str, Solved] = {}

    def get(name: str) -> Solved:
        if name not in got:
            got[name] = _solve_case(tmp_path_factory, name, **RUNS[name])
        return got[name]

    return get


def _assert_annualized_investment(results: dict[str, pd.DataFrame]) -> None:
    """The annualized investment and fixed cost invested of the plants of :data:`BUILT` (reinvest_automatic, lifetime 30:
    from the start of operation to the end of the run).  The investment is an event at the start of operation, the
    decision's capital over its years in service inside the horizon, and its annualized value is that event divided by the
    period's investment factor (spread evenly over the period's years)::

        investment[d]          = MW_new[d] · A · Σ_{d' ≥ d} F_inv(d') / F_inv(d),
                                 A = invest_cost · 1000 · 0.05 / (1 − 1.05^−30) / 1.05 (coal_plant: 24 781.50 CUR/MW/yr)
        fixed cost invested[d] = MW_operating[d] · fixed_cost · 1000
        MW_new = coal_plant {p2025: 100, p2030: 50}, so MW_operating = {p2020: 0, p2025: 100, p2030: 150, p2035: 150};
                 lead_plant the same way, by the period its capacity starts to operate in

    The system columns are the sums of the two plants.  Before: the yearly annuity of every vintage operating in the
    period."""
    unit = results["cost_unit_annualized__d"]
    system = results["annualized_costs__d"].set_index("period")
    for d in PERIODS:
        total = {"investment": 0.0, "fixed cost invested": 0.0}
        for u, plant in BUILT.items():
            operating = sum(mw for start, mw in plant.build.items() if start <= d)
            want = {"investment": plant.build.get(d, 0.0) * plant.annuity * sum(F_INV[x] for x in _later(d)) / F_INV[d],
                    "fixed cost invested": operating * plant.fixed_cost * 1000.0}
            rows = unit[(unit["period"] == d) & (unit["unit"] == u)]
            for line, amount in want.items():
                assert (rows[line].sum() if len(rows) else 0.0) * MEGA == pytest.approx(amount, rel=1e-7, abs=1e-6), (u, d, line)
                total[line] += amount
        for line, amount in total.items():
            assert system.loc[d, line] * MEGA == pytest.approx(amount, rel=1e-7, abs=1e-6), (d, line)


@pytest.mark.solver
def test_chain_reports_the_costs_of_the_single_solve(solved) -> None:
    """With a CO2 cap per period: every cost result of the chain equals the single solve's, and
    the CO2 price of a period (its dual ÷ the realizing solve's own factor) is unchanged.

    Hand anchors (the module docstring's factors) of coal_plant: the fixed cost of new capacity in each period it is paid,
    the 100 MW decided in p2025 in p2025, 100 · 1e5 · F_ops(p2025) = 37.3154 M, and with the 50 MW of p2030 the 150 MW
    in service in p2030, 150 · 1e5 · F_ops(p2030); the fixed cost of the existing 500 MW in p2030, 500 · 1e5 ·
    F_ops(p2030) = 153.35 M, which is 50 M a year (before: the chain charged 100 · 1e5 · (F(p2025) + F(p2030))
    from the solve's own start = 82.72 M, and 600 MW in p2030)."""
    chain, single = solved("built_chain").costs(), solved("built_single").costs()
    _assert_same_results(chain, single)
    discounted = chain["cost_unit_discounted__d"]
    assert _row(discounted, "p2025")["fixed cost invested"] * MEGA == pytest.approx(
        100.0 * FIXED * F_OPS["p2025"], rel=1e-7)
    assert 100.0 * FIXED * F_OPS["p2025"] == pytest.approx(37.3154e6, rel=1e-5)
    assert _row(discounted, "p2030")["fixed cost invested"] * MEGA == pytest.approx(
        150.0 * FIXED * F_OPS["p2030"], rel=1e-7)
    assert _row(discounted, "p2030")["fixed cost pre-existing"] * MEGA == pytest.approx(
        500.0 * FIXED * F_OPS["p2030"], rel=1e-7)
    assert _row(chain["cost_unit_annualized__d"], "p2030")["fixed cost pre-existing"] * MEGA == pytest.approx(
        500.0 * FIXED, rel=1e-7)
    _assert_annualized_investment(chain)
    _assert_annualized_investment(single)
    price = chain["group_CO2_price_annual__d"].set_index("period")["co2_limit"]
    assert (price > 0).any()


@pytest.mark.solver
def test_lead_time_costs_in_the_period_capacity_starts_operating(solved) -> None:
    """lead_plant: the decisions of p2020 (80 MW) and p2025 (30 MW) start operating in p2025 and p2030.  The investment and
    the fixed cost of new capacity are reported where the capacity starts operating, as for capacity built without a
    lead time (:func:`_assert_annualized_investment` has one formula for both plants): nothing in p2020 (the y2020 solve,
    which decides the p2020 investment, reports no investment cost), the p2020 decision in p2025, reported by the solve
    that realizes p2025."""
    discounted = solved("built_chain").costs()["cost_unit_discounted__d"]
    first = discounted[(discounted["period"] == "p2020") & (discounted["unit"] == LEAD)]
    assert (first[["investment", "fixed cost invested"]].fillna(0.0) == 0.0).all().all()
    start = _row(discounted, "p2025", LEAD)
    assert start["solve"] == "y2025_5week"
    assert start["investment"] * MEGA == pytest.approx(
        80.0 * BUILT[LEAD].annuity * sum(F_INV[d] for d in _later("p2025")), rel=1e-7)
    assert start["fixed cost invested"] * MEGA == pytest.approx(80.0 * 120.0e3 * F_OPS["p2025"], rel=1e-7)


@pytest.mark.solver
def test_nested_invest_and_dispatch_solves_report_the_single_solve(solved) -> None:
    """An investment solve realizes the decisions of p2020 … p2035 (no dispatch) and a dispatch solve runs on the
    capacity it hands over: the investment cost comes once, from the investment solve, the operating costs from
    the dispatch solve, and the results equal the single solve's."""
    _assert_same_results(solved("built_nested").costs(), solved("built_single").costs())


@pytest.mark.solver
def test_unrealized_look_ahead_of_the_last_solve(solved) -> None:
    """A chain y2020, y2025, y2030 whose last solve holds p2035 as an unrealized look-ahead: the fixed costs of
    new capacity are reported in each period up to p2035 (coal_plant's 150 MW in service in p2030 and in p2035: 150 · 1e5 ·
    F_ops(d)), and so is the fixed cost of the existing capacity (p2035: 500 · 1e5 · F_ops(p2035)).  The results
    equal those of one solve over p2020 … p2035 that realizes p2020 … p2030."""
    chain = solved("built_look_ahead_chain").costs()
    _assert_same_results(chain, solved("built_look_ahead_single").costs())
    discounted = chain["cost_unit_discounted__d"]
    assert _row(discounted, "p2035")["fixed cost pre-existing"] * MEGA == pytest.approx(
        500.0 * FIXED * F_OPS["p2035"], rel=1e-7)
    for d in ("p2030", "p2035"):
        assert _row(discounted, d)["fixed cost invested"] * MEGA == pytest.approx(
            150.0 * FIXED * F_OPS[d], rel=1e-7), d


def _summary_totals(csv_dir: Path) -> dict[str, float]:
    """``{"full": …, "realized": …}``: the calculated totals (M CUR) of ``summary_solve.csv``."""
    out: dict[str, float] = {}
    for line in (csv_dir / "summary_solve.csv").read_text(encoding="utf-8").splitlines():
        if line.startswith('"Total cost (calculated) full horizon'):
            out["full"] = float(line.split(",")[1])
        elif line.startswith('"Total cost (calculated) realized periods'):
            out["realized"] = float(line.split(",")[1])
    return out


@pytest.mark.solver
def test_summary_realized_total_leaves_out_the_unrealized_look_ahead(solved) -> None:
    """The chain of the previous test: the summary's realized-periods total is the full-horizon total without the
    rows of p2035, which no solve realizes.  The only costs there are the fixed costs of the two plants, the only
    entities with a fixed cost: coal_plant's existing 500 MW and the 150 MW built in p2025 and p2030, at 1e5 CUR/MW, and
    lead_plant's 110 MW at 1.2e5, all in service in p2035 (no capacity starts to operate in p2035), so full − realized =
    ((500 + 150) · 1e5 + 110 · 1.2e5) · F_ops(p2035) / 1e6 M CUR.  Before, the summary printed the full-horizon total on
    both lines."""
    out = solved("built_look_ahead_chain").out
    totals = _summary_totals(out)
    assert totals["full"] - totals["realized"] == pytest.approx(
        (650.0 * 1.0e5 + 110.0 * 1.2e5) * F_OPS["p2035"] / MEGA, rel=1e-7)
    per_period = pd.read_csv(out / "costs_discounted__d.csv")
    realized = per_period[per_period["period"].isin(PERIODS[:3])].drop(columns=["solve", "period"])
    assert totals["realized"] == pytest.approx(realized.to_numpy().sum(), rel=1e-7)


@pytest.mark.solver
def test_rolls_across_a_period_boundary_report_the_single_solve(solved) -> None:
    """A rolling dispatch over p2020 and p2025 (24 h windows, no storage, so each hour is dispatched alike)
    reports what the same solve without rolling reports: operating costs and the fixed cost of the existing
    500 MW, 500 · 1e5 · F_ops(d) in each period, discounted from the start of the run also in the rolls that
    hold p2025 only."""
    rolling = solved("rolls").costs()
    _assert_same_results(rolling, solved("no_rolls").costs())
    discounted = rolling["cost_unit_discounted__d"]
    for d in ("p2020", "p2025"):
        assert _row(discounted, d)["fixed cost pre-existing"] * MEGA == pytest.approx(
            500.0 * FIXED * F_OPS[d], rel=1e-7), d


FIXED_LINES = ["fixed cost pre-existing", "fixed cost reduction of divestments"]


@pytest.mark.solver
@pytest.mark.parametrize("unit", list(RETIRED), ids=["long", "short"])
def test_retirement_costs(solved, unit) -> None:
    """A part K of the existing capacity (reinvest_automatic: the capacity is replaced at its end of life, so the
    retirement counts until the end of the run) retires in p2025: 100 of coal_plant's 500 MW, 60 of short_plant's 300 MW.
    It counts in p2025 … p2035 for both lifetimes: the saving of fixed cost is the fixed cost F the K MW no longer pay,
    reported in each of those periods, −K · F · F_ops(d) (the operations factor, as the fixed cost of existing capacity is
    charged; coal_plant in p2025: −100 · 1e5 · 3.73154 = −37.3154 M), the same in the chain and the single solve.  The fixed
    cost of the existing capacity stays that of the user's capacity.

    The salvage settlement is what each solve charges (D(5) = 1.04^−5, F_inv the investment factors, discount_rate
    5 %, offset 0, af = 0.05 / (1 − 1.05^−L) / 1.05): the retired MW receives the net salvage value S at the start of p2025,
    gives back the existing plant's level salvage credits a_x = S·1.05^−L·af over its periods the solve sees, and,
    with lifetime 10, also the level price of its replacement (online in p2030 at the invest_cost, its own salvage
    credit netted in: A − a_x, A = invest_cost·af) over the replacement's periods the solve sees.  The single solve sees
    p2020 … p2035; the chain's y2025 solve its history p2020 and its own p2025, p2030 (its horizon):

        lifetime 30 (one plant past the horizon): settlement = −K·(S·D(5) − a_x·Σ_seen F_inv)
        lifetime 10: settlement = −K·(S·D(5) − a_x·(F_inv(p2020) + F_inv(p2025)) + (A − a_x)·Σ_{seen, ≥ p2030}
                     F_inv)

    The settlement is reported by event (each cost line in the period it happens): *salvage economic* −K·S·D(5)
    at p2025 (received); the existing plant's credits given back, +K·a_x·Σ_seen,plant F_inv, as *salvage
    replaced* where the plant's end of life is reported (lifetime 30: past the horizon, so the last period p2035;
    lifetime 10: p2030); with lifetime 10 the replacement's capital given back, *replacement* −K·A·Σ_{seen, ≥
    p2030} F_inv at p2030 (where the replacement would come online; *retirement* holds only the existing plant's
    settlement, which has no contract: 0), and its salvage credits, *salvage replaced* +K·a_x·Σ_{seen, ≥ p2030}
    F_inv at its end of life (year 20, the horizon end: the last period p2035).  The lines add up to the settlement; the
    cost tables show the salvage causes as one *salvage* line, their sum per period.  Annualized: each line divided by the
    investment factor of the period it is reported in."""
    plant = RETIRED[unit]
    k, fixed, salvage = plant.retire, plant.fixed_cost * 1000.0, plant.salvage * 1000.0
    cases = {kind: solved(f"retired_{kind}").costs() for kind in ("chain", "single")}
    stems = ("cost_unit_discounted__d", "cost_unit_annualized__d")
    of_unit = {kind: {stem: costs[stem][costs[stem]["unit"] == unit][["period", "unit", *FIXED_LINES]] for stem in stems}
               for kind, costs in cases.items()}
    _assert_same_results(of_unit["chain"], of_unit["single"])
    window = _later("p2025")
    af = 0.05 / (1.0 - 1.05 ** -plant.lifetime) / 1.05
    a_x = salvage * 1.05 ** -plant.lifetime * af
    capital = plant.invest_cost * 1000.0 * af
    seen = {"single": PERIODS, "chain": ["p2020", "p2025", "p2030"]}
    assert -100.0 * FIXED * F_OPS["p2025"] == pytest.approx(-37.3154e6, rel=1e-5)
    for kind, results in cases.items():
        periods = seen[kind]
        want = {("p2025", "salvage economic"): -k * salvage * 1.04 ** -5}
        if plant.lifetime > 20.0:
            want[("p2035", "salvage replaced")] = k * a_x * sum(F_INV[d] for d in periods)
        else:
            later = sum(F_INV[d] for d in periods if d >= "p2030")
            want[("p2030", "salvage replaced")] = k * a_x * (F_INV["p2020"] + F_INV["p2025"])
            want[("p2030", "replacement")] = -k * capital * later
            want[("p2035", "salvage replaced")] = k * a_x * later
        for d in PERIODS:
            row, yearly = (_row(results[stem], d, unit) for stem in stems)
            for line in ("retirement", "replacement", "salvage"):
                # The cost tables show the salvage causes as one salvage line.
                amount = sum(v for (p_, cause), v in want.items() if p_ == d and cause.startswith(line))
                assert row[line] * MEGA == pytest.approx(amount, rel=1e-7, abs=1e-3), (kind, d, line)
                assert yearly[line] * MEGA == pytest.approx(amount / F_INV[d], rel=1e-7, abs=1e-3), (kind, d, line)
            assert row["fixed cost pre-existing"] * MEGA == pytest.approx(plant.existing * fixed * F_OPS[d], rel=1e-7), d
            mw = k if d in window else 0.0
            assert row["fixed cost reduction of divestments"] * MEGA == pytest.approx(
                -mw * fixed * F_OPS[d], rel=1e-7, abs=1e-6), d
            assert yearly["fixed cost reduction of divestments"] * MEGA == pytest.approx(
                -mw * fixed, rel=1e-7, abs=1e-6), d


@pytest.mark.solver
@pytest.mark.parametrize("kind", ["single", "chain", "nested"])
def test_retired_existing_capacity_stays_in_the_existing_column(solved, kind) -> None:
    """coal_plant: 500 MW existing (lifetime 30, in service p2020 … p2035), exactly 100 MW retired in p2025.  The
    capacity table's existing is the 500 MW before any retirement in every period, the retirement is divested in
    p2025 only, and total = existing + Σ invested − Σ divested = 500, 400, 400, 400 (docs/results.md).  The same in
    the single solve, the chain (whose later solves carry the retirement) and an investment solve followed
    by a dispatch solve (which dispatches every period after the retirement).  Short_plant, replaced within the run: 300, then
    240 MW."""
    capacity = pd.read_csv(solved(f"retired_{kind}").out / "unit_capacity__d.csv")
    for unit, plant in RETIRED.items():
        rows = capacity[capacity["unit"] == unit].set_index("period")
        assert list(rows.index) == PERIODS
        assert rows["existing"].tolist() == pytest.approx([plant.existing] * 4, rel=1e-9)
        assert rows["divested"].fillna(0.0).tolist() == pytest.approx([0.0, plant.retire, 0.0, 0.0], abs=1e-9)
        assert rows["total"].tolist() == pytest.approx([plant.existing] + [plant.existing - plant.retire] * 3, rel=1e-9)
        assert rows["invested"].fillna(0.0).tolist() == pytest.approx([0.0] * 4, abs=1e-9)

# ---------------------------------------------------------------------------
# Stochastic: the realization model
# ---------------------------------------------------------------------------
#
# ``stoch_realized_dispatch.json``: the stochastic solve ``stoch_rd`` (one period p2035, a fan of identical
# forecasts high / low revealed at t0001, a realized designation rlz) invests in the peaker (shared first-stage
# investment); the realization solve ``stoch_rd_realized_dispatch`` dispatches p2035 on that capacity.  Here
# with fixed costs (wind: existing 100 MW, peaker: new) and inflation, p2035 representing 5 years.

STOCH_RD_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_realized_dispatch.json"
STOCH_RD_CHAIN = ["init", "base", "stoch"]
STOCH_RD_VALUES = [["model", "flextool", "social_discount_rate", b64(0.04, "float")],
                   ["unit", "wind", "fixed_cost", b64(10.0, "float")],
                   ["unit", "peaker", "fixed_cost", b64(20.0, "float")],
                   ["solve", "stoch_rd", "years_represented", b64_map({"p2035": 5.0})],
                   ["solve", "stoch_rd_realized_dispatch", "years_represented", b64_map({"p2035": 5.0})]]


def _stoch_variant(tmp_path_factory, name: str, mutate) -> Path:
    data = json.loads(STOCH_RD_JSON.read_text(encoding="utf-8"))
    mutate(data)
    out = tmp_path_factory.mktemp(f"{name}_json") / f"{name}.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


def _deterministic(data: dict) -> None:
    """The fixture without its fan: one deterministic solve that invests and dispatches p2035."""
    data["parameter_values"] = [pv for pv in data["parameter_values"]
                                if pv[2] not in ("stochastic_branches", "include_stochastics")
                                and not (pv[0] == "model" and pv[2] == "solves")]
    data["parameter_values"].append(["model", "flextool", "solves",
                                     b64({"value_type": "str", "data": ["stoch_rd"]}, "array"), "init"])


@pytest.mark.solver
def test_stochastic_realization_reports_the_deterministic_twin(tmp_path_factory) -> None:
    """The stochastic solve with identical forecasts and its realization solve report what the deterministic twin
    reports: the investment and its fixed cost once (from the stochastic solve, at p2035), the operations and
    the fixed cost of the existing wind from the realization solve, whose fixed investment is not charged
    again."""
    stoch = _results(tmp_path_factory, "stoch_rd_costs", STOCH_RD_VALUES, STOCH_RD_CHAIN, fixture_json=STOCH_RD_JSON)
    twin = _results(tmp_path_factory, "stoch_rd_twin", STOCH_RD_VALUES, STOCH_RD_CHAIN,
                    fixture_json=_stoch_variant(tmp_path_factory, "stoch_rd_det", _deterministic))
    _assert_same_results(stoch, twin)


def _realized_fan_chain_db(tmp_path_factory) -> tuple[str, str]:
    """The fan → realize → next solve chain of :func:`test_chain_of_realized_fans_reports_from_the_run_start`,
    built from the schema JSON."""
    import spinedb_api as api

    def m(d: dict, name: str):
        return api.Map(list(d), list(d.values()), index_name=name)

    steps = [f"t{i:04d}" for i in range(1, 9)]
    # Wind CF per branch: (p2030 steps, p2040 steps); the t0001 forecast covers both periods, the t0005 one p2040.
    cf = {"high": (0.9, 0.9), "low": (0.3, 0.25), "rlz": (0.5, 0.6)}
    profile = m({b: m({"t0001": m(dict(zip(steps, [c30] * 4 + [c40] * 4)), "time"),
                       "t0005": m(dict(zip(steps[4:], [c40] * 4)), "time")}, "analysis_time")
                 for b, (c30, c40) in cf.items()}, "branch")

    def fan(period: str, at: str):
        return m({period: m({b: m({at: m({r: w}, "realized")}, "analysis_time")
                             for b, (r, w) in {"high": ("no", 0.5), "low": ("no", 0.5),
                                               "rlz": ("yes", 0.0)}.items()}, "branch")}, "period")

    def solve(name: str, period: str, timeset: str, at: str) -> list:
        own = api.Array([period])
        return [("solve", name, "solve_mode", "single_solve"),
                ("solve", name, "period_timeset", m({period: timeset}, "period")),
                ("solve", name, "years_represented", m({period: 2.0}, "period")),
                ("solve", name, "invest_periods", own), ("solve", name, "realized_invest_periods", own),
                ("solve", name, "realized_periods", own), ("solve", name, "stochastic_branches", fan(period, at)),
                # The forecasts are solved: deterministic, the default since 4.7.0, would ignore them.
                ("solve", name, "dispatch_realization_method", "within_solve")]

    entities = [("model", "flextool"), ("timeline", "tl"), ("timeset", "ts30"), ("timeset", "ts40"),
                ("node", "elec"), ("unit", "wind"), ("unit__outputNode", ("wind", "elec")), ("profile", "wprof"),
                ("unit__node__profile", ("wind", "elec", "wprof")), ("group", "g"), ("group__unit", ("g", "wind")),
                ("solve", "s30"), ("solve", "s40")]
    values = [
        ("model", "flextool", "solves", api.Array(["s30", "s40"])),
        ("model", "flextool", "social_discount_rate", 0.1),
        ("timeline", "tl", "timestep_duration", m({t: 1.0 for t in steps}, "time")),
        ("timeset", "ts30", "timeline", "tl"), ("timeset", "ts30", "timeset_duration", m({"t0001": 4.0}, "time")),
        ("timeset", "ts40", "timeline", "tl"), ("timeset", "ts40", "timeset_duration", m({"t0005": 4.0}, "time")),
        ("node", "elec", "node_type", "balance"), ("node", "elec", "inflow", -100.0),
        ("node", "elec", "penalty_up", 10000.0), ("node", "elec", "penalty_down", 10000.0),
        ("unit", "wind", "existing", 0.0), ("unit", "wind", "efficiency", 1.0),
        ("unit", "wind", "virtual_unitsize", 1.0), ("unit", "wind", "invest_method", "invest_total"),
        ("unit", "wind", "invest_cost", 1000.0), ("unit", "wind", "lifetime_technical", 30.0),
        ("unit", "wind", "discount_rate", 0.05), ("unit", "wind", "invest_max_total", 1000.0),
        ("unit", "wind", "fixed_cost", 10.0),
        ("unit__outputNode", ("wind", "elec"), "other_operational_cost", 1.0),
        ("unit__node__profile", ("wind", "elec", "wprof"), "profile_method", "upper_limit"),
        ("profile", "wprof", "profile", profile),
        ("group", "g", "include_stochastics", "yes"),
        *solve("s30", "p2030", "ts30", "t0001"), *solve("s40", "p2040", "ts40", "t0005")]
    url = new_db(tmp_path_factory.mktemp("realized_fan_chain") / "chain.sqlite", alternatives=[("a", "")],
                 scenarios=[("sc", False, "")], scenario_alternatives=[("sc", "a", None)], entities=entities,
                 entity_alternatives=[("node", ("elec",), "a", True), ("unit", ("wind",), "a", True)],
                 parameter_values=[(c, e, p, v, "a") for c, e, p, v in values])
    return url, "sc"


@pytest.mark.solver
def test_chain_of_realized_fans_reports_from_the_run_start(tmp_path_factory) -> None:
    """Two stochastic solves in a chain, each with a fan of forecasts high / low (weights 0.5) and a realized
    designation rlz at its own period's start: s30 (p2030) → s30__realized_dispatch → s40 (p2040) →
    s40__realized_dispatch.  Before: the run stopped ("periods ['p2030_rlz'] have no year from the start of the
    run"); the realized branch copy p2030_rlz is no period of the run, its operations are reported by the
    realization solve at the year of its real period p2030.

    By hand: p2030 and p2040 each represent 2 years, so the run years are Y = 0 (p2030) and 2 (p2040); inflation
    r = 0.1, offsets ops 0.5 / inv 0 (the defaults)::

        F_inv(d) = Σ_{y=0,1} 1.1^-(Y_d + y)         F_inv = {p2030: 1.909091, p2040: 1.577761}
        F_ops(d) = Σ_{y=0,1} 1.1^-(Y_d + y + 0.5)   F_ops = {p2030: 1.820247, p2040: 1.504336}

    Both investments and operations of s40 are discounted from the start of the run (Y = 2), not from the
    start of s40, in the reported costs and in s40's own objective (item 242): its p_inflation_op of p2040 is
    1.1^-2.5 + 1.1^-3.5 = 1.504336.  Wind: annuity A = 1000 · 1000 · 0.05 / (1 − 1.05^−30) / 1.05 (paid at year
    starts) = 61 953.75 CUR/MW/yr, fixed cost
    10 000 CUR/MW/yr, reinvest_automatic (operates to the end of the run).  The builds: the low forecast must
    cover the demand of 100 MW (penalty 1e4): 100 / 0.3 = 333.33 MW in p2030, 100 / 0.25 = 400 MW in p2040, so
    66.67 MW more.  Discounted: p2030 333.33 · A · (F_inv(p2030) + F_inv(p2040)), p2040 66.67 · A · F_inv(p2040);
    fixed cost invested the capacity in service in d (333.33 MW in p2030, 400 MW in p2040) · 10 000 · F_ops(d);
    the annualized investment is that event ÷ F_inv(d).
    Operations: the realized wind (CF 0.5 / 0.6, enough for the demand) produces 100 MWh/h at 1 CUR/MWh: 0.876 M/yr
    annualized, · F_ops(d) discounted."""
    from flextool.engine import run_chain_from_db
    from flextool.process_outputs.write_outputs import write_outputs

    url, scen = _realized_fan_chain_db(tmp_path_factory)
    work = tmp_path_factory.mktemp("realized_fan_chain_w")
    steps = run_chain_from_db(url, scen, work_folder=work, keep_solutions=True)
    assert list(steps) == ["s30", "s30__realized_dispatch", "s40", "s40__realized_dispatch"]
    s40_ops = _d(steps["s40"].flex_data.p_inflation_op)
    assert s40_ops["p2040"] == pytest.approx(1.1 ** -2.5 + 1.1 ** -3.5, rel=1e-12)
    assert s40_ops["p2040"] == pytest.approx(1.504336, rel=1e-6)
    last = next(reversed(list(steps.values())))
    write_outputs(scenario_name=scen, output_location=str(work), subdir=scen, write_methods=["csv"],
                  flex_data=last.flex_data, solution=last.solution, solve_name=last.solve_name,
                  flex_data_provider=getattr(last, "flex_data_provider", None),
                  raw_output_dir=str(work / "output_raw"))
    out = work / "output_csv" / scen
    f_inv = {"p2030": 1.0 + 1.1 ** -1, "p2040": 1.1 ** -2 + 1.1 ** -3}
    f_ops = {"p2030": 1.1 ** -0.5 + 1.1 ** -1.5, "p2040": 1.1 ** -2.5 + 1.1 ** -3.5}
    annuity = 1000.0 * 1000.0 * 0.05 / (1.0 - 1.05 ** -30) / 1.05
    built = {"p2030": 100.0 / 0.3, "p2040": 100.0 / 0.25 - 100.0 / 0.3}
    window = {"p2030": ["p2030", "p2040"], "p2040": ["p2040"]}
    operations = 100.0 * 1.0 * 8760.0
    discounted = pd.read_csv(out / "cost_unit_discounted__d.csv")
    annualized = pd.read_csv(out / "cost_unit_annualized__d.csv")
    for d in ("p2030", "p2040"):
        row = _row(discounted, d, "wind")
        event = built[d] * annuity * sum(f_inv[p] for p in window[d])
        operating = sum(built[p] for p in built if p <= d)
        assert row["investment"] * MEGA == pytest.approx(event, rel=1e-6), d
        assert row["fixed cost invested"] * MEGA == pytest.approx(operating * 10_000.0 * f_ops[d], rel=1e-6), d
        assert row["other operational"] * MEGA == pytest.approx(operations * f_ops[d], rel=1e-6), d
        row = _row(annualized, d, "wind")
        assert row["investment"] * MEGA == pytest.approx(event / f_inv[d], rel=1e-6), d
        assert row["fixed cost invested"] * MEGA == pytest.approx(operating * 10_000.0, rel=1e-6), d
        assert row["other operational"] * MEGA == pytest.approx(operations, rel=1e-6), d


FAN_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_two_period_invest.json"


FAN_VALUES = [["model", "flextool", "social_discount_rate", b64(0.04, "float")],
              ["unit", "wind", "fixed_cost", b64(10.0, "float")],
              ["unit", "peaker", "fixed_cost", b64(20.0, "float")]]
FAN_F_INV = {"p2035": 1.0, "p2040": 1.04 ** -1}
FAN_F_OPS = {"p2035": 1.04 ** -0.5, "p2040": 1.04 ** -1.5}
#: One payment at the start of the one year: the year-end annuity 1050 / 1.05 = 1000 CUR/MW/yr (= the cost).
FAN_ANNUITY = 1.0 * 1000.0 * 0.05 / (1.0 - 1.05 ** -1) / 1.05
FAN_FIXED = 20.0 * 1000.0


def _assert_fan_reports_no_operations(fan: dict[str, pd.DataFrame]) -> None:
    discounted = fan["cost_unit_discounted__d"]
    for d in ("p2035", "p2040"):
        assert _row(discounted, d, "wind")["fixed cost pre-existing"] * MEGA == pytest.approx(
            100.0 * 10.0e3 * FAN_F_OPS[d], rel=1e-7), d
    operations = [c for c in discounted.columns
                  if c not in ("solve", "period", "unit", *TABLE_LINES, "fixed cost pre-existing",
                               "fixed cost invested")]
    assert operations and (discounted[operations].fillna(0.0) == 0.0).all().all()
    total = fan["costs_discounted"].set_index("category").iloc[:, 0]
    assert total.filter(like="penalty").abs().sum() == 0.0
    assert total[["commodity_cost", "other operational", "starts", "co2"]].abs().sum() == 0.0


@pytest.mark.solver
def test_fan_without_realization_reports_investment_and_existing_fixed_cost(tmp_path_factory) -> None:
    """``stoch_two_period_invest.json`` with a shared investment (no recourse): a fan of forecasts high / low
    revealed at p2035 (one year each, p2035 and p2040) and no realization solve.  No operating or penalty cost
    is reported (there are no realized operations); the investment and the fixed cost of new peaker capacity are
    reported in the period it starts operating, over the run's periods it operates in; the fixed cost of the
    existing 100 MW wind is reported in both periods.  With r = 0.04, offsets ops 0.5 / inv 0:
    F_inv = {p2035: 1, p2040: 1.04^-1}, F_ops = {p2035: 1.04^-0.5, p2040: 1.04^-1.5}; peaker annuity
    1 · 1000 · 0.05 / (1 − 1.05^-1) / 1.05 = 1000 CUR/MW/yr (paid at the start of its one year), fixed cost 20 · 1000, wind fixed cost 10 · 1000.

    The builds by hand: the deficit (demand − wind) is 60 / 80 MW (high / low) in p2035 and 90 / 120 MW in
    p2040, penalty 1e4.  A decision of p2040 operates in the p2040 branches, so p2035 builds 80 MW (its larger
    deficit) and p2040 adds the 40 MW that are cheaper there (no p2035 annuity or fixed cost):
    p2035 investment 80 · 1000 · F_inv(p2035); the peaker's lifetime_technical is 1 year, so the p2035 plant is
    replaced in p2040 (reinvest_automatic, at the same invest_cost) and that replacement is reported when it comes
    online: p2040 replacement 80 · 1000 · F_inv(p2040) and investment 40 · 1000 · F_inv(p2040).  The fixed cost of
    new capacity is that of the capacity in service in each period: p2035 80 · 20 000 · F_ops(p2035), p2040 (the
    replacement and the new 40 MW) 120 · 20 000 · F_ops(p2040)."""
    out = _write_csv(tmp_path_factory, "stoch_fan_costs", FAN_VALUES, ["init", "base", "stoch"],
                     fixture_json=FAN_JSON)
    fan = {stem: pd.read_csv(out / f"{stem}.csv") for stem in COST_STEMS if (out / f"{stem}.csv").exists()}
    discounted = fan["cost_unit_discounted__d"]
    first = _row(discounted, "p2035", "peaker")
    assert first["investment"] * MEGA == pytest.approx(80.0 * FAN_ANNUITY * FAN_F_INV["p2035"], rel=1e-7)
    assert first["fixed cost invested"] * MEGA == pytest.approx(80.0 * FAN_FIXED * FAN_F_OPS["p2035"], rel=1e-7)
    second = _row(discounted, "p2040", "peaker")
    assert second["investment"] * MEGA == pytest.approx(40.0 * FAN_ANNUITY * FAN_F_INV["p2040"], rel=1e-7)
    assert second["replacement"] * MEGA == pytest.approx(80.0 * FAN_ANNUITY * FAN_F_INV["p2040"], rel=1e-7)
    assert second["fixed cost invested"] * MEGA == pytest.approx(120.0 * FAN_FIXED * FAN_F_OPS["p2040"], rel=1e-7)
    _assert_fan_reports_no_operations(fan)
    # The fan's LP is solved, so what it computes is reported (not the investment-only output of a Benders solve
    # without its final solve result): the investment marginal value of the peaker in both investment periods, and
    # the capacity-margin penalty category (0: the fixture has no capacity margin).  The fan realizes no dispatch,
    # so its tables per time step have a header and no row, and they are written as in 4.8.0.
    marginal = pd.read_csv(out / "unit_invest_marginal__d.csv")
    assert set(marginal["period"]) == {"p2035", "p2040"}, marginal
    total = fan["costs_discounted"].set_index("category").iloc[:, 0]
    assert total["capacity margin penalty"] == 0.0
    for name in ("costs__dt.csv", "node__dt.csv"):
        lines = (out / name).read_text(encoding="utf-8").splitlines()
        assert lines and not [x for x in lines if x.split(",")[1:2] in (["p2035"], ["p2040"])], (name, lines)


FAN_LEAD_TIME = [["unit", "peaker", "construction_lead_time", b64(1.0, "float")]]


@pytest.mark.solver
def test_fan_without_realization_reports_lead_time_investment(tmp_path_factory) -> None:
    """The fan of :func:`test_fan_without_realization_reports_investment_and_existing_fixed_cost` with a
    construction lead time of 1 year for the peaker: a decision of p2035 starts to operate in p2040 (a decision of
    p2040 would start after the horizon and is not offered).  Nothing operates in the p2035 branches, so the one
    shared p2035 decision covers the larger p2040 deficit, 120 MW (low).  It operates in the p2040 branches,
    whose weights 0.25 + 0.75 sum to 1, so the reported costs are the unweighted amounts, at p2040:
    investment 120 · 1000 · F_inv(p2040) = 115 384.62, fixed cost invested 120 · 20 000 · F_ops(p2040); annualized
    120 · 1000 and 120 · 20 000 per year in p2040 only.  Before: the start p2040 is not a realized investment
    period of the fan, so nothing was reported."""
    fan = _results(tmp_path_factory, "stoch_fan_lead", FAN_VALUES + FAN_LEAD_TIME, ["init", "base", "stoch"],
                   fixture_json=FAN_JSON)
    discounted = fan["cost_unit_discounted__d"]
    assert _row(discounted, "p2040", "peaker")["investment"] * MEGA == pytest.approx(120.0 * 1000.0 / 1.04,
                                                                                    rel=1e-7)
    # Moved from the decision period p2035 to its start p2040: F_inv / F_ops of p2040 only.
    second = _row(discounted, "p2040", "peaker")
    assert second["fixed cost invested"] * MEGA == pytest.approx(120.0 * FAN_FIXED * FAN_F_OPS["p2040"], rel=1e-7)
    annualized = fan["cost_unit_annualized__d"]
    assert _row(annualized, "p2040", "peaker")["investment"] * MEGA == pytest.approx(120.0 * FAN_ANNUITY,
                                                                                    rel=1e-7)
    assert _row(annualized, "p2035", "peaker")["investment"] == pytest.approx(0.0, abs=1e-12)
    _assert_fan_reports_no_operations(fan)


@pytest.mark.solver
def test_after_reveal_fan_reports_the_shared_reveal_period_investment(tmp_path_factory) -> None:
    """The fan under ``invest_solve_branching_method = investments_after_reveal_period`` (alternative
    ``after_reveal``: realized periods [p2035]): the reveal period's investment is one decision of both forecasts,
    the p2040 investments are per forecast and are not realized.

    The p2035 deficits are 60 (high) / 80 (low) MW at penalty 1e4 per MWh, far above a MW's yearly annuity 1000 and
    fixed cost 20 000, so the shared p2035 build covers the larger one: 80 MW.  Its weights 0.25 + 0.75 sum to 1,
    so the reported cost is the unweighted amount: investment 80 · 1000 · F_inv(p2035), fixed cost invested
    80 · 20 000 · F_ops(p2035); annualized 80 · 1000 and 80 · 20 000.  The fixed cost of the existing wind is
    reported in p2035.  Under ``investments_at_reveal_period`` with the reveal at the first period every
    investment is per forecast and none is realized (``test_recourse_invest_gate``)."""
    fan = _results(tmp_path_factory, "stoch_after_reveal", FAN_VALUES, ["init", "base", "stoch", "after_reveal"],
                   fixture_json=FAN_JSON)
    discounted = fan["cost_unit_discounted__d"]
    first = _row(discounted, "p2035", "peaker")
    assert first["investment"] * MEGA == pytest.approx(80.0 * FAN_ANNUITY * FAN_F_INV["p2035"], rel=1e-7)
    assert first["fixed cost invested"] * MEGA == pytest.approx(80.0 * FAN_FIXED * FAN_F_OPS["p2035"], rel=1e-7)
    assert _row(discounted, "p2035", "wind")["fixed cost pre-existing"] * MEGA == pytest.approx(
        100.0 * 10.0e3 * FAN_F_OPS["p2035"], rel=1e-7)
    annualized = _row(fan["cost_unit_annualized__d"], "p2035", "peaker")
    assert annualized["investment"] * MEGA == pytest.approx(80.0 * FAN_ANNUITY, rel=1e-7)
    assert annualized["fixed cost invested"] * MEGA == pytest.approx(80.0 * FAN_FIXED, rel=1e-7)


# ---------------------------------------------------------------------------
# Behaviour-change notice
# ---------------------------------------------------------------------------

@pytest.mark.solver
@pytest.mark.parametrize("case, solves", [("chain", "y2020_5week, y2025_5week, y2030_5week, y2035_5week"),
                                          ("built_nested", "cc_invest, cc_dispatch")])
def test_notice_lists_every_solve_of_the_run_once(solved, case, solves) -> None:
    (notice,) = solved(case).notices
    assert f"Affected solves: {solves}." in notice and NOTICE_MARKER in notice


@pytest.mark.solver
@pytest.mark.parametrize("case", ["built_chain", "built_single"], ids=["no_marker", "single_solve"])
def test_no_notice(solved, case) -> None:
    assert solved(case).notices == []


def test_notice_is_registered_and_written_by_the_upgrade() -> None:
    from flextool.engine._behaviour_changes import BEHAVIOUR_CHANGES
    from flextool.update_flextool.db_migration import v77

    assert NOTICE_ID in BEHAVIOUR_CHANGES
    assert NOTICE_ID in v77._V77_UNCONDITIONAL_MARKERS


@pytest.mark.solver
def test_solved_chain_has_the_run_fields(solved) -> None:
    """Every solve of a solved chain carries the run-level fields, so its output write does not fall back to the
    solve's own factors."""
    steps = solved("chain").steps
    assert len(steps) == 4 and all(s.flex_data is not None for s in steps.values())
    assert all(s.flex_data.p_inflation_op_run is not None and s.flex_data.p_inflation_inv_run is not None
               for s in steps.values())
