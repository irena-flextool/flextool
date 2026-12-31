"""One sub-solve solved several times with other data or settings (``engine/solve/_orchestration/_lp_solver.py``) and the N-1 rows that a solve
is given (``FlexData.n_1_rows``).

Hand values: the triangle of ``tests/model/test_n_1_security.py`` (ab, ac and cb 100 MW each, equal reactances, 180 MW at B, gA 20 and
gB 50 CUR/MWh, two steps of one hour).  P = the output of gA.  Without rows for outages ab carries 2/3 P ≤ 100: P = 150, 4500 CUR/h.
After an outage of ab the other way round carries all of P ≤ 100: with that row P = 100, 6000 CUR/h."""
from __future__ import annotations

import copy
import dataclasses

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.model._n_1_security import candidates, overload_cells, rows_to_write
from flextool.engine.output._coarse_flows import var_values
from flextool.engine.solve._orchestration._lp_solver import LpSolver
from tests.engine._unit_db import b64, build, cstr_over, make_db, unitsize, utf8
from tests.model._n_1_db import SOLVE, STEPS, names, triangle

pytestmark = pytest.mark.solver


def _changed(data, **fields):
    out = copy.copy(data)
    for name, value in fields.items():
        setattr(out, name, value)
    return out


def _with_rows(data, pairs: list[tuple[str, str]], steps=STEPS):
    """*data* with the rows of *pairs* ``(line, outage)`` in *steps* as those to write."""
    rows = rows_to_write(data)
    keep = pl.DataFrame({"p": [p for p, _o in pairs], "o": [o for _p, o in pairs]}, schema={"p": pl.Utf8, "o": pl.Utf8})
    chosen = rows.filter(pl.struct(pl.col("p", "o").cast(pl.Utf8)).is_in(keep.select(pl.struct("p", "o")).to_series().implode())
                         & pl.col("t").cast(pl.Utf8).is_in(list(steps)))
    assert chosen.height == len(pairs) * len(steps)
    return _changed(data, n_1_rows=chosen)


def _ga(step) -> dict[str, float]:
    size = unitsize(step, "gA")
    rows = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "gA")
    return {t: round(v * size, 4) for t, v in rows.select("t", "value").iter_rows()}


def _run(tmp_path_factory, alt: str, monkeypatch, solve_again, extra=(), **network):
    """The run of the triangle with *solve_again* ``(solve, data)`` in the place of the solve; ``solve(data, **settings)`` is one
    solve, with *settings* changed in its ``SolveSettings``."""
    entities, values = triangle(extra=extra, **network)
    url, scenario = make_db(tmp_path_factory, alt=alt, entities=entities, values=values, base_chain=["init"])
    real, outcomes = LpSolver.solve, []

    def solving(self, data, settings):
        def solve(data, **changed):
            outcomes.append(real(self, data, dataclasses.replace(settings, **changed)))
            return outcomes[-1]
        return solve_again(solve, data)

    monkeypatch.setattr(LpSolver, "solve", solving)
    steps = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(alt), keep_solutions=True)
    [step] = steps.values()
    return step, outcomes


@pytest.mark.parametrize("save_memory", [False, True], ids=["in_process", "save_memory"])
def test_a_solve_is_repeated_with_more_rows(tmp_path_factory, monkeypatch, save_memory) -> None:
    """No row (P = 150), the row of ac after ab in the first step (100, 150), all rows (100, 100): each solve builds its own LP
    and the run goes on with the last."""
    if save_memory:
        monkeypatch.setenv("FLEXTOOL_SAVE_MEMORY", "1")

    def again(solve, data):
        solve(_with_rows(data, []))
        solve(_with_rows(data, [("ac", "ab")], STEPS[:1]))
        return solve(data)

    step, outcomes = _run(tmp_path_factory, f"again_{int(save_memory)}", monkeypatch, again)
    assert step.flex_data is outcomes[-1].data
    assert [o.acceptance.accepted for o in outcomes] == [True] * 3 and not any(o.reused for o in outcomes)
    # Over the two hours 9000, 6000 + 4500 and 12 000.
    assert outcomes[1].solution.obj / outcomes[0].solution.obj == pytest.approx(10500.0 / 9000.0, rel=1e-6)
    assert _ga(step) == dict.fromkeys(STEPS, 100.0)


def test_a_rejected_solve_is_an_outcome_and_the_next_one_counts(tmp_path_factory, monkeypatch) -> None:
    """Demand 18 000 MW, no slack at the nodes, two units of 400 MW: the first solve is infeasible.  It is returned, not raised, and the
    run goes on with the second."""
    def again(solve, data):
        nodes = data.nodeBalance.select("n")
        demand = data.p_inflow
        too_much = type(demand)(demand.dims, demand.frame.with_columns(value=pl.col("value") * 100.0))
        solve(_changed(data, nodeBalance_penalty_off=nodes, p_inflow=too_much))
        return solve(data)

    step, outcomes = _run(tmp_path_factory, "again_rejected", monkeypatch, again)
    assert [o.acceptance.accepted for o in outcomes] == [False, True]
    assert "infeasible" in outcomes[0].acceptance.message
    assert _ga(step) == dict.fromkeys(STEPS, 100.0)


def test_the_same_data_again_reuses_the_lp(tmp_path_factory, monkeypatch) -> None:
    _step, outcomes = _run(tmp_path_factory, "again_same", monkeypatch, lambda solve, data: (solve(data), solve(data))[1])
    assert [o.reused for o in outcomes] == [False, True]


@pytest.mark.parametrize("pinned_first", [False, True], ids=["free_then_pinned", "pinned_then_free"])
def test_fixed_investments_do_not_reach_another_solve(tmp_path_factory, monkeypatch, pinned_first) -> None:
    """Demand 150 and gA only: after an outage each line carries all 150, so the free solve builds 50 MW on each of the three lines.
    Fixed at 0 it builds nothing.  Same data and options otherwise, in either order."""
    lines = ("ab", "ac", "cb")
    extra = [["solve", SOLVE, name, names(["p2020"])] for name in ("invest_periods", "realized_invest_periods")]
    for line in lines:
        extra += [["connection", line, "invest_method", b64("invest_no_limit")], ["connection", line, "invest_cost", b64(100.0)],
                  ["connection", line, "lifetime_technical", b64(20.0)]]
    order = [pinned_first, not pinned_first]

    def again(solve, data):
        columns = utf8(data.pd_invest_set).select("p", "d")
        nothing = {"v_invest_p": columns.with_columns(value=pl.lit(0.0))}
        for pinned in order:
            last = solve(data, pinned_investments=nothing if pinned else None)
        return last

    step, outcomes = _run(tmp_path_factory, f"again_pinned_{int(pinned_first)}", monkeypatch, again, extra=extra, demand=150.0,
                          units={"gA": 20.0})
    size = unitsize(step, "ab")
    built = [{p: v * size for p, v in utf8(o.solution.value("v_invest_p")).select("p", "value").iter_rows()} for o in outcomes]
    assert built == [dict.fromkeys(lines, pytest.approx(0.0 if pinned else 50.0, abs=1e-3)) for pinned in order]


def test_the_rows_given_are_the_rows_written(tmp_path_factory, monkeypatch) -> None:
    """All: 6 pairs in 2 steps, 12 rows a direction.  Given ac after ab in the second step: that row, one overload a direction and one
    cell to show it in.  Given none: neither rows nor variables."""
    step, _ = _run(tmp_path_factory, "rows_given", monkeypatch, lambda solve, data: solve(data))
    data = step.flex_data
    assert data.n_1_rows is None
    assert sorted(candidates(data).select("p", "o").rows()) == sorted((p, o) for p in ("ab", "ac", "cb") for o in ("ab", "ac", "cb") if o != p)
    assert cstr_over(build(data), "n_1_rating_forward").height == 12

    one = _with_rows(data, [("ac", "ab")], STEPS[1:])
    lp = build(one)
    for side in ("forward", "back"):
        assert utf8(cstr_over(lp, f"n_1_rating_{side}")).select("p", "o", "t").rows() == [("ac", "ab", STEPS[1])]
        assert utf8(lp._vars[f"vq_n_1_overload_{side}"].frame).select("p", "t").rows() == [("ac", STEPS[1])]
    assert overload_cells(one).select("p", "t").rows() == [("ac", STEPS[1])]

    none = build(_with_rows(data, []))
    assert cstr_over(none, "n_1_rating_forward") is None and "vq_n_1_overload_forward" not in none._vars


def test_a_given_row_of_coarse_steps_holds_for_the_whole_step(tmp_path_factory, monkeypatch) -> None:
    """One coarse step of both hours and only the row of ac after ab: one row and one overload, shown in both hours; P = 100."""
    step, _ = _run(tmp_path_factory, "rows_coarse", monkeypatch, lambda solve, data: solve(_with_rows(data, [("ac", "ab")])),
                   extra=[["group", "net", "new_stepduration", b64(2.0)]])
    assert cstr_over(build(step.flex_data), "n_1_rating_forward_coarse").height == 1
    assert _ga(step) == {STEPS[0]: 100.0}    # one column, at the first hour
    shown = utf8(var_values(step.solution, step.flex_data, "vq_n_1_overload_forward"))
    assert shown.select("p", "t").rows() == [("ac", t) for t in STEPS]
