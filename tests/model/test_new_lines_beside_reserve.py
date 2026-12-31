"""The outage of a line that splits the network, with a ``large_failure_ratio``: a new AC line in whole units that joins the same two sides counts beside the reserve, with
what it has free (``engine/model/_free_capacity.py``, ``preprocess/flex_data/_free_capacity.py``).

Hand values, CUR per hour.  k: A-B, 100 MW, ratio 1 at B.  Load 80 at B; gA at A 20 CUR/MWh, gB at B 50, 30 MW, which holds reserve for nothing; a shortfall costs 100 CUR/MWh.  q is a
new line A-B with the reactance of k at X per hour.  Out: 80 MW on k, 30 of reserve, 50 short: 1600 + 5000 = **6600** (a MW of gB is one less on k and one less of reserve).

* **80 MW**: 40 on each: 40 ≤ 30 + (80 − 40): **1600** + X, built below X = 5000 (without the term 10 short: 2600 + X, below 4000).  X = 4500: 6100.  The next solve: with N-1 security k is an
  outage as any other, q has 80 after it, and the reserve row has the free capacity too: 1600.
* **60 MW**: 40 ≤ 30 + 20: 6100 as well.  The next solve with N-1 security: 60 MW are all that q can carry alone: 1200 + 1000 = **2200**; without it 1600.  The results of the first solve say it: 20 MW
  above the rating of q after the outage of k.
* **40 MW** (100 after an outage would be another matter): nothing is free: 1600 + 1000 + 4500 = 7100: not built, 6600.  With ``post_outage_rating_ratio`` 1.5 it has 20 free: 6100.
* **Downward** reserve, ratio at A, gA holds 30 MW of it.  Out: gB gives its 30 MW, since that takes nothing from the reserve: 50 on k, 20 short: 1000 + 1500 + 2000 = **4500**.  Built: 40 ≤ 30 + 40:
  1600 + X, below X = 2900.
* **q holds reserve itself**: q of 45 MW: 40 on it, 5 MW free, which it can hold as reserve or not: they count once.  30 + 5 ≤ 40: 5 short: 1600 + 500 + X.
* **Both ends in one group**: ratio 1 at A too, where gC holds nothing: power goes to B only, the same values.
* **k is new too**, both with a ratio at B, gB has 100 MW with 30 of reserve: neither 80 · 50 = 4000; one: 30 MW on it, 600 + 2500 + X; both: 1600 + 2 X.  X = 500: both, **2600**; 1300: none (4200, 4400), **4000**.
* **A third area**: q leads from B to D.  r from A to D is there: 2/3 of 80 on k, 53.33, and 26.67 on q: 53.33 ≤ 30 + 80 − 26.67: 1600 + X.  If the solve can retire r, q may lead nowhere: it does not
  count: 23.33 short: 1600 + 2333.33 + X, X = 1000: **4933.33**.  If r is a new line too: neither joins the two sides alone: the same with 2 X: X = 500: 4933.33.
* **Any size** (*linear*), without N-1 security: nothing is free: 100 CUR/MWh for 10 MW beside 1600 + X for 80 MW, or 50 on q and 30 on k as flows are fixed by the reactance: a half each: 80 MW built for
  40 of flow is not needed: 40 MW: 1600 + 1000 + X / 2.
* **Two circuits, one fails** (*equal_circuit_share*): k does not split the network: a half of its flow is asked for, and q is no part of it.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered, line_report, lost_report, uncovered_report
from flextool.engine.output._reserve_report import free_capacity, reserve_requirement_report
from tests.engine._unit_db import RunCache, b64, build, cstr_over, write_run_outputs
from tests.model._n_1_db import SOLVE
from tests.model._split_units import side_by_side
from tests.model.test_lines_in_service import _said
from tests.model.test_lines_in_service_reserve import METHODS, chain, checked, decides, in_service, new, old, per_hour, secure, solved, solved_together
from tests.model.test_n_1_injection import LINK, Model
from tests.model.test_n_1_results import _of
from tests.model.test_n_1_split import _plant, _ratio

pytestmark = pytest.mark.solver

_RUNS = RunCache()
N_0, N_1 = "dc_power_flow_n_0", "dc_power_flow_n_1"


def _model(q: "dict | None", *, k: dict | None = None, method: str = N_1, ud: str = "up", more: dict | None = None, b: tuple[float, float] = (30.0, 1.0)) -> Model:
    lines = {"k": ("AB", k or {"existing": 100.0}), **({} if q is None else {"q": ("AB", q)}), **(more or {})}
    model = _ratio(Model(demand={"B": 80.0}, lines=lines, method=method, ud=ud), "B" if ud == "up" else "A", line="k")
    _plant(model, "gA", 400.0, 20.0, 0.075 if ud == "down" else None)
    _plant(model, "gB", b[0], 50.0, b[1] if ud == "up" else None)
    model.values = [[*v[:3], b64(100.0)] if v[2] == "penalty_reserve" else v for v in model.values]
    return model


def _uncovered(step) -> "float | None":
    found = largest_uncovered(step.flex_data, step.solution)
    return None if found is None else round(found[0], 3)


@METHODS
def test_a_new_line_counts_with_what_it_has_free(tmp_path_factory, rounds) -> None:
    """Five lines, each with N-1 security and without it (the reserve alone): it is built in the same cases."""
    #: ``{case: (MW, X, ratio, built, cost)}``
    cases = {"80": (80.0, 4500.0, 1.0, 1.0, 6100.0), "too_dear": (80.0, 5100.0, 1.0, 0.0, 6600.0), "60": (60.0, 4500.0, 1.0, 1.0, 6100.0), "40": (40.0, 4500.0, 1.0, 0.0, 6600.0),
             "40_after_an_outage_60": (40.0, 4500.0, 1.5, 1.0, 6100.0)}
    models = {f"{case}.{name}.": _model(new(size, x, post_outage_rating_ratio=ratio), method=method) for case, (size, x, ratio, _built, _cost) in cases.items()
              for name, method in (("n1", N_1), ("n0", N_0))}
    step = solved_together(tmp_path_factory, models, ["solve", SOLVE, "n_1_solve_method", b64(rounds)])
    assert in_service(step) == {f"{case}.{name}.q": cases[case][3] for case in cases for name in ("n1", "n0")}
    assert per_hour(step) == pytest.approx(2 * (3 * 6100.0 + 2 * 6600.0), rel=1e-6)
    checked(step)
    steps = Steps(step.flex_data, None)
    # Of the network with N-1 security: 50 MW have nothing to replace them where the line is not built, and a line of 60 MW cannot carry all 80.
    for report, value in ((uncovered_report, "uncovered"), (lost_report, "lost")):
        rows = report(step.flex_data, step.solution, steps).filter((pl.col("time") == "t0001") & (pl.col(value) > 1e-3)).select("outage", value).rows()
        end = " (fast up)" if value == "uncovered" else ""
        assert dict(rows) == {f"{case}.n1.k{end}": pytest.approx(50.0, abs=1e-3) for case in ("too_dear", "40")}, value
    loading = line_report(step.flex_data, step.solution, steps).filter((pl.col("time") == "t0001") & (pl.col("overload") > 1e-3))
    assert {(line, outage): mw for line, outage, mw in loading.select("connection", "outage", "overload").iter_rows()} == {
        (f"{case}.n1.q", f"{case}.n1.k"): pytest.approx(20.0, abs=1e-3) for case in ("60", "40_after_an_outage_60")}


@pytest.mark.parametrize("method, dispatch", [(N_1, 1600.0 + 2200.0), (N_0, 1600.0 + 1600.0)])
def test_the_next_solve_counts_it_too(tmp_path_factory, method, dispatch) -> None:
    """Lines of 80 and 60 MW: with N-1 security that of 60 MW may not be above its rating after the outage."""
    inv, disp = chain(tmp_path_factory, side_by_side({f"{size:.0f}.": _model(new(size, 4500.0), method=method) for size in (80.0, 60.0)}))
    assert in_service(inv) == {"80.q": 1.0, "60.q": 1.0}
    assert disp.flex_data.dc_line_switched is None and disp.flex_data.reserve_free_line.height > 0
    assert per_hour(disp) == pytest.approx(dispatch, rel=1e-6)
    for step in (inv, disp):
        checked(step)
    if method == N_1:
        assert largest_overload(disp.flex_data, disp.solution) is None and _uncovered(disp) is None


@pytest.mark.parametrize("ud", ["up", pytest.param("down", marks=pytest.mark.release_only)])
def test_what_is_free_counts_where_no_reserve_is_held(tmp_path_factory, ud) -> None:
    """X = 500, q and a third area C, where gC may hold 2 MW of reserve: 40 of 40 are free: 1600 + 500 = 2100.  The outage of k gets no block, and q holds together what it splits for the model."""
    more = {"cb": ("CB", {"existing": 30.0})} if ud == "up" else {"ca": ("CA", {"existing": 10.0})}
    model = _plant(_model(new(80.0, 500.0), ud=ud, more=more, b=(30.0, 0.0)), "gC", 100.0, 55.0, 0.02)
    step = solved(tmp_path_factory, model, ["solve", SOLVE, "n_1_solve_method", b64("violated_constraints")])
    assert per_hour(step) == pytest.approx(2100.0, rel=1e-6) and in_service(step) == {"q": 1.0}
    assert step.flex_data.n_1_injection_blocks.height == 0 and secure(step)
    checked(step)


def test_the_other_ways_round(tmp_path_factory) -> None:
    """Downward reserve; and a ratio at both ends, with N-1 security and without it."""
    step = solved_together(tmp_path_factory, {"built.": _model(new(80.0, 2800.0), ud="down"), "dear.": _model(new(80.0, 3000.0), ud="down")})
    assert in_service(step) == {"built.q": 1.0, "dear.q": 0.0} and per_hour(step) == pytest.approx(4400.0 + 4500.0, rel=1e-6)
    checked(step)
    step = solved_together(tmp_path_factory, {f"{name}.": _ratio(_model(new(60.0, 4500.0), method=method), "A", line="k") for name, method in (("n1", N_1), ("n0", N_0))})
    assert in_service(step) == {"n1.q": 1.0, "n0.q": 1.0} and per_hour(step) == pytest.approx(2 * 6100.0, rel=1e-6)
    checked(step)
    free = free_capacity(step.flex_data, step.solution).filter(pl.col("t") == "t0001")
    assert dict(free.select("f", "value").iter_rows()) == {"n1.k": pytest.approx(20.0, abs=1e-3), "n0.k": pytest.approx(20.0, abs=1e-3)} and free.height == 2


def test_its_own_reserve_counts_once(tmp_path_factory) -> None:
    models = {f"{name}.": _model(new(45.0, 1000.0), method=method).reserve("q", "B", 1.0, cls=LINK) for name, method in (("n1", N_1), ("n0", N_0))}
    step = solved_together(tmp_path_factory, models)
    assert in_service(step) == {"n1.q": 1.0, "n0.q": 1.0} and per_hour(step) == pytest.approx(2 * 3100.0, rel=1e-6)
    checked(step)


@pytest.mark.parametrize("method", [N_1, pytest.param(N_0, marks=pytest.mark.release_only)])
def test_two_new_lines(tmp_path_factory, method) -> None:
    def model(x: float) -> Model:
        return _ratio(_model(new(100.0, x), k=new(100.0, x), method=method, more={"ac": ("AC", {"existing": 100.0})}, b=(100.0, 0.3)), line="q")
    step = solved_together(tmp_path_factory, {"built.": model(500.0), "dear.": model(1300.0)})
    assert in_service(step) == {"built.k": 1.0, "built.q": 1.0, "dear.k": 0.0, "dear.q": 0.0} and per_hour(step) == pytest.approx(2600.0 + 4000.0, rel=1e-6)
    checked(step)


@pytest.mark.parametrize("method", [pytest.param(N_1, marks=pytest.mark.release_only), N_0])
def test_a_line_that_may_lead_nowhere_does_not_count(tmp_path_factory, method) -> None:
    """r is there, can go, or is new."""
    models = {f"{name}.": _model(None, method=method, more={"r": ("AD", r), "q": ("DB", new(80.0, 1000.0))})
              for name, r in (("there", {"existing": 100.0}), ("can_go", old(100.0, 0.0)), ("new", new(100.0, 0.0)))}
    step = solved_together(tmp_path_factory, models)
    assert set(in_service(step).values()) == {1.0} and per_hour(step) == pytest.approx(2600.0 + 2 * 4933.333333, rel=1e-6)
    checked(step)


def test_a_line_of_any_size_does_not_count(tmp_path_factory) -> None:
    linear = new(80.0, 1000.0, capacity_integrality_method="linear")
    step = solved(tmp_path_factory, _model(linear, method=N_0))
    assert step.flex_data.reserve_free_line is None and "v_free_capacity" not in build(step.flex_data)._vars
    assert per_hour(step) == pytest.approx(1600.0 + 1000.0 + 500.0, rel=1e-6)


def test_one_circuit_of_two_splits_nothing(tmp_path_factory) -> None:
    k = {"existing": 2.0, "virtual_unitsize": 50.0, "large_failure_method": "equal_circuit_share"}
    step = solved(tmp_path_factory, _model(new(80.0, 100.0), k=k, method=N_0))
    assert step.flex_data.reserve_free_line is None
    step = solved(tmp_path_factory, _model(new(80.0, 100.0), k={**k, "large_failure_method": "whole_flow"}, method=N_0))
    assert step.flex_data.reserve_free_line.select("p_fail", "p").unique().rows() == [("k", "q")]


def test_a_rating_below_the_capacity_is_refused(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match="post_outage_rating_ratio below 1: q"):
        solved(tmp_path_factory, _model(new(80.0, 4500.0, post_outage_rating_ratio=0.9), method=N_0))


def test_the_warning_and_the_tables(tmp_path_factory, coded_log) -> None:
    """The new line of 60 MW: after the outage of k all 80 MW are on it, which the solve did not ask to avoid."""
    model = _model(new(60.0, 4500.0))
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt="lis_reserve", base_chain=["init"], entities=model.entities, values=[*model.values, *decides()], results=True)
    tables = write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp("beside"))
    [said] = _said(coded_log(), "W-0411")
    assert "20 MW" in said and "q" in said and "reserve" not in said.split("20 MW")[1]
    assert _of(tables, "n_1_worst_outage_dt_e", "overload_outage")["q"] == ["k", "k"]
    assert _of(tables, "n_1_loading_dt_e", "overload")["q"] == [pytest.approx(20.0, abs=1e-3)] * 2


def test_names(tmp_path_factory) -> None:
    """With N-1 security B is all there is on the side: the reserve at B and the line go into the row of the requirement, no line has a row."""
    problem = build(solved(tmp_path_factory, _model(new(80.0, 4500.0))).flex_data)
    assert "v_free_capacity" in problem._vars and cstr_over(problem, "reserve_free_capacity").height == 2
    assert "v_n_1_deployed" not in problem._vars
    summary, _provider, _violations = reserve_requirement_report(*(lambda s: (s.flex_data, s.solution))(solved(tmp_path_factory, _model(new(80.0, 4500.0)))))
    row = summary.row(0, named=True)
    assert (row["requirement"], row["provided"], row["counted"], row["shortfall"]) == (
        pytest.approx(40.0, abs=1e-3), pytest.approx(row["provided"]), pytest.approx(row["provided"] + 40.0, abs=1e-3), pytest.approx(0.0, abs=1e-6))
