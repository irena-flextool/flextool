"""N-1 security with AC lines in whole units that the solve decides, beside outages that reserve replaces: units, storages, links that leave the network and lines that
split it (``engine/model/_n_1_injection.py``, ``_n_1_switched.py``).

Hand values, CUR per hour; X is the cost of the new line q per hour in service.  Every line has a reactance of 0.1 p.u. (1000 MW/rad).

**Behind a new line.**  A has a load of 100 MW, U (10 CUR/MWh, 100 MW, ``large_failure_ratio`` 1) and L (60); R at B (40 CUR/MWh, 100 MW) holds all the reserve.  A-C
is a line of no use.  q joins A and B, 80 MW.  Out: no reserve comes to A, U = 0: 60 · 100 = **6000**.  Built: U + the output of R ≤ 80, a MW of R in the place of L is
one of U less: U = 80, L = 20: **2000** + X.  Built below X = 4000.  A storage or a link in the place of U gives 80 MW for nothing: 1200 + X.

*Each large_failure_method*, U = 4 × 25 MW, q of 20 MW at X = 900, a shortfall at 2000 CUR/MWh.  After the outage 20 MW can come:
*whole_flow*: U = 20: 200 + 4800 + 900 = **5900**; *equal_subunit_share*: U / 4 ≤ 20: U = 80: 800 + 1200 + 900 = **2900**; *full_subunit_always*: 25 MW whatever U
is, 5 short: 1000 + 10000 + 900 = **11900**; *full_subunit_when_online*: 25 with a subunit online, so none is and q is not built: **6000**; *exact_subunit*: min(U, 25) ≤ 20:
**5900**.  q of 30 MW at X = 900 brings a full subunit: 1000 + 900 for all but *whole_flow*, where U = 30: 300 + 4200 + 900 = **5400**.

**The bounds.**  A-B is there with 100 MW and q beside it; load 200 at A, U 100 MW, R 300 MW at 20 CUR/MWh; overloads cost nothing.  Out: R gives 100 over A-B, and 100 more
after the outage of U: 1000 + 2000 = **3000**.  A-B then holds 0.2 rad: 200 MW on the susceptance of q, whose bound is 100 before an outage and 1000 · 100 MW / 1000 more for the
loss.  With half of it only 100 MW come over A-B after the outage: L gives 100, 7000 or more, and q would be built at X = 1000 (4000).  *Flow:* without A-B q carries 100 before and
200 after the outage: 3000 + X with the bound 100 + 100.

**A line that can be retired** in the place of q, F per hour: kept 2000 + F, retired 6000, since its reserve is cut off.

**In a loop.**  The town of ``test_n_1_injection`` (A-B 40, A-C 60, C-B 50 MW, R1 100 MW at B, R2 50 MW at C): U = 85, **1750**.  With q of 40 MW beside A-B of an import i_B from B 0.8 is
on the two and 0.2 on A-C, of i_C 0.4 and 0.6: 0.2 i_B + 0.6 i_C ≤ 60 and 0.8 i_B + 0.4 i_C ≤ 80 hold for i_B = i_C = 50: U = 100, **1000** + X.  Built below X = 750.

**The side of a line that splits the network.**  ab (100 MW, ratio 1 at B), load 80 at B; gA 20, gB 60, gC 50 CUR/MWh; only gC at C holds reserve.  *Inside*: C-B of 30 MW is there, f = 30, gB
= 50: **3600**.  With q of 100 MW beside it both take a half: f = 60, gB = 20: 1200 + 1200 = **2400** + X.  *A part that hangs on it*: C is joined to B by q alone.  Out: f = 0: **4800**.  Built: **1600** + X.
*Joined to both sides*: q joins B and C, q2 A and C.  If both are there the outage of ab splits nothing, so the reserve at C is not counted: 4800 as without them.
"""
from __future__ import annotations

import copy

import polars as pl
import pytest

from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered, line_report, lost_report, uncovered_report
from flextool.engine.output._reserve_report import reserve_requirement_report
from tests.engine._unit_db import RunCache, b64, build, cstr_over, unitsize, utf8
from tests.model._n_1_db import ONE_METHOD, SOLVE, by_index, names
from tests.model._split_units import side_by_side
from tests.model.test_n_1_injection import LINK, STORAGE, Model, _town
from tests.model.test_n_1_split import _plant, _ratio

pytestmark = pytest.mark.solver

_RUNS = RunCache()
METHODS = pytest.mark.parametrize("rounds", ["all_constraints", "violated_constraints"])
FREE = [["group", "net", "penalty_n_1_overload", b64(0.0)]]


def new(mw: float, x: float, **values) -> dict:
    """A new line of *mw* that costs *x* per hour in service."""
    return {"virtual_unitsize": mw, "fixed_cost": x * 8.76 / mw, "invest_cost": 0.0, "discount_rate": 0.0, "lifetime_technical": 40.0, "reactance": 0.1,
            "capacity_integrality_method": "integer", "invest_method": "invest_no_limit", **values}


def old(mw: float, x: float, **values) -> dict:
    return new(mw, x, existing=1.0, invest_method="retire_no_limit", **values)


def decides(solve: str = SOLVE) -> list:
    return [*(["solve", solve, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")), ["solve", solve, "solver_mip_gap", b64(0.0)]]


def solved(tmp_path_factory, model: Model, *extra):
    entities, values = model.rows(*decides(), *extra)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="lis_reserve", base_chain=["init"], entities=entities, values=values)
    return next(iter(steps.values()))


def solved_together(tmp_path_factory, cases: "dict[str, Model]", *extra):
    """The *cases* side by side in one solve, the names of each after its key: the cost of the solve is the sum of theirs."""
    both = side_by_side(cases)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="lis_reserve", base_chain=["init"], entities=both.entities, values=[*both.values, *decides(), *extra])
    return next(iter(steps.values()))


def chain(tmp_path_factory, model: Model, *extra) -> tuple:
    """``(inv, disp)``: the solve that decides the lines, and a dispatch of the same period after it."""
    same = lambda s: [["solve", s, "period_timeset", by_index("period", {"p2020": "2day"})], ["solve", s, "solve_mode", b64("single_solve")],  # noqa: E731
                      ["solve", s, "years_represented", by_index("period", {"p2020": 1.0})], ["solve", s, "realized_periods", names(["p2020"])]]
    entities, values = model.rows(*decides("inv"), *same("inv"), *same("disp"), ["model", "flexTool", "solves", names(["inv", "disp"])], *extra)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt="lis_reserve", base_chain=["init"], entities=[*entities, ["solve", "inv", None], ["solve", "disp", None]], values=values)
    return steps["inv"], steps["disp"]


def per_hour(step, solution=None) -> float:
    return (step.solution if solution is None else solution).obj / 8760.0


def mw(step, *processes: str) -> dict[str, float]:
    """The net flow of each process in the first step, from its first arc's source to its sink."""
    out = dict.fromkeys(processes, 0.0)
    for family, sign in (("v_flow", 1.0), ("v_flow_back", -1.0)):
        for p, v in utf8(step.solution.value(family)).filter((pl.col("t") == "t0001") & pl.col("p").is_in(processes)).select("p", "value").iter_rows():
            out[p] += sign * v * unitsize(step, p)
    return {p: pytest.approx(v, abs=1e-3) for p, v in out.items()}


def in_service(step) -> dict[str, float]:
    return {p: round(v, 6) for p, v in utf8(step.solution.value("v_line_in_service")).select("p", "value").iter_rows()}


def shortfall_at(model: Model, price: float) -> Model:
    model.values = [[*v[:3], b64(price)] if v[2] == "penalty_reserve" else v for v in model.values]
    return model


def solved_with(step, **fields) -> float:
    """The cost per hour of the solve *step* with other values in ``n_1_switched_injection``: ``{column: factor}``; ``loss``: of the largest loss in the bounds of all."""
    data = copy.copy(step.flex_data)
    data.n_1_switched_injection = data.n_1_switched_injection.with_columns(pl.col(name) * factor for name, factor in fields.items())
    solution = build(data).solve(options={"mip_rel_gap": 0.0})
    assert solution.optimal
    return solution.obj / 8760.0


def checked(step) -> None:
    """The reserve requirement of the solution is the one of the model."""
    _summary, _provider, violations = reserve_requirement_report(step.flex_data, step.solution)
    assert violations.height == 0, violations


def secure(step) -> bool:
    return largest_overload(step.flex_data, step.solution) is None and largest_uncovered(step.flex_data, step.solution) is None


# ─── a unit, a storage, a link ─────────────────────────────────────────────


def _behind(q: dict, *, plant: dict | None = None, kind: str = "unit", ud: str = "up", **kwargs) -> Model:
    model = Model(lines={"ac": ("AC", {"existing": 100.0}), "q": ("AB", q)}, **kwargs).unit("L", "A").unit("R1", "B", 100.0).reserve("R1", "B", 1.0)
    if kind == "unit":
        return model.unit("U", "A", **{"mw": 100.0, **(plant or {})}).reserve("U", "A", 0.0, large_failure_ratio=1.0)
    if kind == "storage":
        model.add("storage", "S", storage_method="discharge_only", unit_size_energy=1000.0, unit_size_flow=100.0, efficiency=1.0, number_of_existing_storages=1.0,
                  storage_state_start=1.0, storage_start_end_method="fix_start")
        return model.add("storage__node", ["S", "A"]).reserve("S", None, 0.0, cls=STORAGE, large_failure_ratio=1.0)
    model.node("X", reserve=False).unit("V", "X", 100.0).link("hv", "X", "A", existing=100.0, is_DC="yes")
    return model.reserve("hv", "A", 0.0, cls=LINK, large_failure_ratio=1.0)


#: ``{case: (what fails, X, built, cost)}``; the key ends with a dot.
BEHIND = {"unit.": ("unit", 3900.0, 1.0, 5900.0), "dear.": ("unit", 4100.0, 0.0, 6000.0), "storage.": ("storage", 3900.0, 1.0, 5100.0), "link.": ("link", 3900.0, 1.0, 5100.0)}


@METHODS
def test_reserve_behind_a_new_line(tmp_path_factory, rounds) -> None:
    step = solved_together(tmp_path_factory, {key: _behind(new(80.0, x), kind=kind) for key, (kind, x, _built, _cost) in BEHIND.items()},
                           ["solve", SOLVE, "n_1_solve_method", b64(rounds)])
    assert in_service(step) == {f"{key}q": built for key, (_kind, _x, built, _cost) in BEHIND.items()}
    assert per_hour(step) == pytest.approx(5900.0 + 6000.0 + 5100.0 + 5100.0, rel=1e-6)
    checked(step)
    assert secure(step)
    # Not built: U gives nothing, and the outage of A-C leaves no line: there is nothing to report.
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None)).filter(pl.col("time") == "t0001")
    assert not report["connection"].str.starts_with("dear.").any()
    for key, name in (("unit.", "U"), ("storage.", "S"), ("link.", "hv")):
        [row] = report.filter(pl.col("connection") == f"{key}q").iter_rows(named=True)
        assert (abs(row["flow_after"]), row["rating_after"], row["outage"]) == (pytest.approx(80.0, abs=1e-3), 80.0, f"{key}{name} (fast up)")


def test_each_failure_method(tmp_path_factory) -> None:
    cases = {(20.0, "whole_flow"): (1.0, 5900.0), (20.0, "equal_subunit_share"): (1.0, 2900.0), (20.0, "full_subunit_always"): (1.0, 11900.0),
             (20.0, "full_subunit_when_online"): (0.0, 6000.0), (20.0, "exact_subunit"): (1.0, 5900.0), (30.0, "whole_flow"): (1.0, 5400.0),
             (30.0, "full_subunit_always"): (1.0, 1900.0), (30.0, "full_subunit_when_online"): (1.0, 1900.0), (30.0, "exact_subunit"): (1.0, 1900.0)}

    def model(size: float, method: str) -> Model:
        plant = {"mw": 4.0, "virtual_unitsize": 25.0, "large_failure_method": method, **({"startup_method": "integer"} if method == "full_subunit_when_online" else {})}
        return shortfall_at(_behind(new(size, 900.0), plant=plant), 2000.0)
    key = "{:.0f}{}.".format
    step = solved_together(tmp_path_factory, {key(*case): model(*case) for case in cases})
    assert in_service(step) == {f"{key(*case)}q": built for case, (built, _cost) in cases.items()}
    assert per_hour(step) == pytest.approx(5900.0 + 2900.0 + 11900.0 + 6000.0 + 5900.0 + 5400.0 + 3 * 1900.0, rel=1e-6)
    checked(step)
    # Of the full subunit of 25 MW 5 cannot come over a line of 20; all others are secure.
    uncovered = uncovered_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    assert uncovered["outage"].unique().to_list() == ["20full_subunit_always.U (fast up)"]
    assert largest_uncovered(step.flex_data, step.solution) == (pytest.approx(5.0, abs=1e-3), "20full_subunit_always.U (fast up)")
    assert largest_overload(step.flex_data, step.solution) is None


def test_a_retirement_that_cuts_reserve_off(tmp_path_factory) -> None:
    """Kept at F = 3900 and retired at 4100.  The objective has F of what exists as a saving."""
    step = solved_together(tmp_path_factory, {"kept.": _behind(old(80.0, 3900.0)), "retired.": _behind(old(80.0, 4100.0))})
    assert in_service(step) == {"kept.q": 1.0, "retired.q": 0.0}
    assert per_hour(step) + 3900.0 + 4100.0 == pytest.approx(5900.0 + 6000.0, rel=1e-6)
    checked(step)
    assert secure(step)


def _bounds(beside: bool, x: float) -> Model:
    lines = {**({"ab": ("AB", {"existing": 100.0})} if beside else {"ac": ("AC", {"existing": 100.0})}), "q": ("AB", new(100.0, x))}
    model = Model(lines=lines, demand={"A": 200.0}).unit("L", "A").unit("U", "A", 100.0).reserve("U", "A", 0.0, large_failure_ratio=1.0)
    return _plant(model, "gB", 300.0, 20.0, 1.0)


def test_the_bounds_are_reached_and_needed(tmp_path_factory) -> None:
    step = solved(tmp_path_factory, _bounds(True, 1500.0), *FREE)
    assert in_service(step) == {"q": 0.0} and per_hour(step) == pytest.approx(3000.0, rel=1e-6)
    assert solved_with(step, per_lost=1.0) == pytest.approx(3000.0, rel=1e-6)
    assert solved_with(step, per_lost=0.5) == pytest.approx(4500.0, rel=1e-6)
    step = solved(tmp_path_factory, _bounds(False, 500.0), *FREE)
    assert in_service(step) == {"q": 1.0} and per_hour(step) == pytest.approx(3500.0, rel=1e-6)
    assert solved_with(step, most=1.0) == pytest.approx(3500.0, rel=1e-6)
    # The most that it carries before the outage: 50 less is 50 of R less, which L gives.
    assert solved_with(step, most=0.5) == pytest.approx(3500.0 + 50.0 * 40.0, rel=1e-6)


def test_the_bound_of_the_angle_over_lines_that_may_not_be_there(tmp_path_factory) -> None:
    """A-B is retirable for nothing instead of being there for sure: the only reserve is behind it, and the bound comes from the path over it."""
    model = _bounds(True, 1500.0)
    model.values = [v for v in model.values if not (v[0] == "connection" and v[1] == "ab")] + [["connection", "ab", k, b64(v)] for k, v in old(100.0, 0.0).items()]
    step = solved(tmp_path_factory, model, *FREE)
    assert in_service(step) == {"ab": 1.0, "q": 0.0} and per_hour(step) == pytest.approx(3000.0, rel=1e-6)
    assert solved_with(step, per_lost=0.5) == pytest.approx(4500.0, rel=1e-6)


@ONE_METHOD
def test_in_a_loop(tmp_path_factory, rounds) -> None:
    cases = {"built.": _town().link("q", "A", "B", **new(40.0, 700.0)), "dear.": _town().link("q", "A", "B", **new(40.0, 800.0))}
    step = solved_together(tmp_path_factory, cases, ["solve", SOLVE, "n_1_solve_method", b64(rounds)])
    assert in_service(step) == {"built.q": 1.0, "dear.q": 0.0}
    assert per_hour(step) == pytest.approx(1700.0 + 1750.0, rel=1e-6)
    checked(step)
    assert secure(step)


def test_downward_reserve_behind_a_new_line(tmp_path_factory) -> None:
    """K draws 90 MW at A and fails; G at A gives up to 90 for nothing and holds no reserve.  gB at B, 100 MW at 20 CUR/MWh, has a load of 50 MW and all the downward reserve, up to
    its output, at 100 CUR/MWh for a shortfall.  q of 30 MW.  Out: 90 short: 9000 + 1000 = 10000.  Built: gB gives 80, 30 of it to A.  After the outage of K it gives y less, and what G
    has too much goes to B: 30 − y ≥ −30: y = 60, 30 short: 1600 + 3000 = 4600 + X."""
    def model(x: float) -> Model:
        model = Model(lines={"ac": ("AC", {"existing": 100.0}), "q": ("AB", new(30.0, x))}, demand={"B": 50.0}, ud="down")
        model.unit("G", "A", 90.0).unit("K", "A", 90.0, side="input").reserve("K", "A", 0.0, large_failure_ratio=1.0)
        model.add("profile", "all").add("unit__node__profile", ["K", "A", "all"], profile_method="fixed")
        model.values.append(["profile", "all", "profile", b64(1.0)])
        return shortfall_at(_plant(model, "gB", 100.0, 20.0, 1.0), 100.0)
    step = solved_together(tmp_path_factory, {"built.": model(5300.0), "dear.": model(5500.0)})
    assert in_service(step) == {"built.q": 1.0, "dear.q": 0.0}
    assert per_hour(step) == pytest.approx(9900.0 + 10000.0, rel=1e-6)
    checked(step)
    uncovered = uncovered_report(step.flex_data, step.solution, Steps(step.flex_data, None)).filter(pl.col("time") == "t0001")
    assert dict(uncovered.select("outage", "uncovered").iter_rows()) == {"built.K (fast down)": pytest.approx(30.0, abs=1e-3), "dear.K (fast down)": pytest.approx(90.0, abs=1e-3)}


# ─── a line that splits the network ────────────────────────────────────────


def _side(lines: dict) -> Model:
    model = _ratio(Model(demand={"B": 80.0}, lines={"ab": ("AB", {"existing": 100.0}), **lines}))
    return _plant(_plant(_plant(model, "gA", 400.0, 20.0), "gB", 100.0, 60.0), "gC", 100.0, 50.0, 1.0)


@ONE_METHOD
def test_the_side_of_a_split(tmp_path_factory, rounds) -> None:
    there = {"cb": ("CB", {"existing": 30.0})}
    cases = {"inside.": {**there, "q": ("CB", new(100.0, 1100.0))}, "inside_dear.": {**there, "q": ("CB", new(100.0, 1300.0))}, "hangs.": {"q": ("CB", new(100.0, 3100.0))},
             "hangs_dear.": {"q": ("CB", new(100.0, 3300.0))}, "both.": {"q": ("CB", new(100.0, 3100.0)), "q2": ("AC", new(1.0, 5000.0))}}
    step = solved_together(tmp_path_factory, {key: _side(lines) for key, lines in cases.items()}, ["solve", SOLVE, "n_1_solve_method", b64(rounds)])
    assert in_service(step) == {"inside.q": 1.0, "inside_dear.q": 0.0, "hangs.q": 1.0, "hangs_dear.q": 0.0, "both.q": 0.0, "both.q2": 0.0}
    assert per_hour(step) == pytest.approx(3500.0 + 3600.0 + 4700.0 + 4800.0 + 4800.0, rel=1e-6)
    checked(step)
    assert secure(step)
    report = lost_report(step.flex_data, step.solution, Steps(step.flex_data, None)).filter(pl.col("outage").str.ends_with("ab") & (pl.col("time") == "t0001"))
    assert dict(report.select("outage", "lost").iter_rows()) == {f"{key}ab": pytest.approx(0.0, abs=1e-3) for key in cases}


# ─── relaxed integers, the dispatch after it, names ────────────────────────


def test_relaxed_integers_are_not_called_secure(tmp_path_factory) -> None:
    """X = 3900 for 80 MW: 48.75 a MW of q brings one of U in the place of L, worth 50: 80 MW, as built.  X = 5000: 62.5 is too much: none.  At 160 MW for 6000 (37.5 a MW) 100 are built: 0.625 of it."""
    step = solved(tmp_path_factory, _behind(new(160.0, 6000.0)), ["solve", SOLVE, "reduce_network_detail_method", b64("whole_units")])
    assert in_service(step) == {"q": pytest.approx(0.625, abs=1e-6)}
    assert per_hour(step) == pytest.approx(1000.0 + 3750.0, rel=1e-6)
    checked(step)
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None))
    assert report["flow_after"].null_count() == report.height > 0
    assert uncovered_report(step.flex_data, step.solution, Steps(step.flex_data, None)) is None


def test_the_dispatch_has_the_security_of_the_investment_solve(tmp_path_factory) -> None:
    """The dispatch gives what the investment solve planned, whether the line was built, not built or retired, in a loop and on the side of a split."""
    models = {"built.": _behind(new(80.0, 3900.0)), "dear.": _behind(new(80.0, 4100.0)), "retired.": _behind(old(80.0, 4100.0)),
              "loop.": _town().link("q", "A", "B", **new(40.0, 700.0)), "side.": _side({"q": ("CB", new(100.0, 3100.0))})}
    inv, disp = chain(tmp_path_factory, side_by_side(models))
    assert in_service(inv) == {"built.q": 1.0, "dear.q": 0.0, "retired.q": 0.0, "loop.q": 1.0, "side.q": 1.0}
    assert disp.flex_data.dc_line_switched is None and disp.flex_data.n_1_switched_injection is None
    units = [p for p in utf8(inv.flex_data.p_unitsize.frame)["p"].to_list() if p.split(".")[-1] in ("U", "L", "R1", "gA", "gB", "gC")]
    assert len(units) == 5 * 3
    assert mw(inv, *units) == {p: v.expected for p, v in mw(disp, *units).items()}
    for step in (inv, disp):
        assert secure(step)
        checked(step)


@pytest.mark.parametrize("coarse", ["ABC", pytest.param("AC", marks=pytest.mark.release_only)], ids=["all_nodes", "without_the_reserve"])
def test_nodes_that_balance_over_two_steps(tmp_path_factory, coarse) -> None:
    """The steps are alike, so the values are those of one step."""
    def model(x: float) -> Model:
        model = _behind(new(80.0, x)).add("group", "slow", new_stepduration=2.0)
        for n in coarse:
            model.add("group__node", ["slow", n])
        return model
    step = solved_together(tmp_path_factory, {"built.": model(3900.0), "dear.": model(4100.0)})
    assert in_service(step) == {"built.q": 1.0, "dear.q": 0.0} and per_hour(step) == pytest.approx(5900.0 + 6000.0, rel=1e-6)
    checked(step)


def test_names(tmp_path_factory) -> None:
    """U in two steps: one switched line, one node with reserve, the area of B or A."""
    problem = build(solved(tmp_path_factory, _behind(new(80.0, 3900.0))).flex_data)
    assert {n for n in problem._vars if n.startswith("v_n_1_")} == {"v_n_1_switched_flow", "v_n_1_area_angle", "v_n_1_deployed", "v_n_1_replaced"}
    # The outage of the line A-C splits the network and has no row; that of U has the row of q in each direction and step.
    assert {name: cstr_over(problem, name).height for name in ("n_1_switched_angle_max", "n_1_area_balance", "n_1_injection_rating_forward")} == {
        "n_1_switched_angle_max": 2, "n_1_area_balance": 2, "n_1_injection_rating_forward": 2}
