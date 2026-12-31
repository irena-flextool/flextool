"""N-1 security in rounds (``n_1_solve_method`` *violated_constraints*): the blocks of the outages that reserve replaces are written only where a solution has no deployment of its reserve
that the lines can carry (``engine/model/_n_1_check.py``, ``_n_1_flows.outages_not_covered``).

Hand values, CUR per hour, of the models of ``test_n_1_injection`` (**the town**: ab 40, ac 60, cb 50 MW; at A a demand of 100, U 10 and L 60 CUR/MWh; R1 100 MW at B and R2 50 MW at C hold
the reserve), ``test_n_1_split`` and ``test_new_lines_beside_reserve``.  An import i_B from B and i_C from C puts 2/3 i_B + 1/3 i_C on ab.

* **E**: the first solve has the requirement alone: U = 100, **1000**.  At most 85 MW can come, whatever is held where: ab is full.  With the block and the row of ab: **1750**.
* **B2** (the *weak line* of 30 MW): f = 80, **1600**; of 80 MW 30 can come over cb: **3600**.
* **Another deployment**: demand 85 and no L.  A reservation of 150 MW makes both plants hold all they have.  In proportion R1 gives 56.67 and R2 28.33: 47.2 MW on ab, 7.2 too much.  R1 35 and
  R2 50 put 40 on it: nothing is written, one solve, **850**.
* **None**: the same with a demand of 100 and L: 85 MW at most: a block, **1750**.
* **A shortfall that is paid for**: the town without L, an overload at 10 000 and a shortfall at 5 000 CUR/MWh: 1000, then 15 MW short: **76 000**.  **An overload that is paid for** (5000):
  10 MW on ab: **51 000**.
* **Case I**: k and a new line q of 80 MW, X = 4500: 6100 with q in the first solve, since the free capacity is there from the start; the dispatch after it **1600**; of 60 MW **2200**."""
from __future__ import annotations

import copy

import numpy as np
import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.model._n_1_check import Chosen, N1Check
from flextool.engine.model._n_1_deployment import most_deployed
from flextool.engine.model._n_1_flows import Steps
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered, line_report
from flextool.engine.solve._orchestration import _n_1_rounds
from flextool.engine.solve._orchestration._lp_solver import LpSolver
from tests.engine._unit_db import b64, build, cstr_over, make_db, utf8
from tests.model._n_1_db import ROLLING, SOLVE, STEPS, by_index
from tests.model._split_units import side_by_side
from tests.model.test_lines_in_service_reserve import _behind, chain, checked, decides, in_service, new, old, per_hour, secure
from tests.model.test_n_1_injection import OVERLOAD_10000, Model, _asks_for_more, _downward, _mw, _town
from tests.model.test_n_1_split import _plant, _three
from tests.model.test_new_lines_beside_reserve import _model as _beside

pytestmark = pytest.mark.solver


@pytest.fixture
def solves(monkeypatch) -> list:
    """What each solve of a run was: ``(cost, blocks (o, t), rows (p, o, t))``; the cost in CUR/h: two steps of an hour stand for a year, and a solve counts in millions."""
    out, real = [], LpSolver.solve

    def solve(self, data, settings):
        outcome = real(self, data, settings)
        blocks, rows = data.n_1_injection_blocks, data.n_1_injection_rows
        out.append((outcome.solution.obj * 1e6 / 8760.0, None if blocks is None else sorted(blocks.select("o", "t").rows()), None if rows is None else sorted(rows.select("p", "o", "t").rows())))
        return outcome

    monkeypatch.setattr(LpSolver, "solve", solve)
    return out


def _run(tmp_path_factory, alt: str, model: Model, *extra, method: str = "violated_constraints") -> list:
    entities, values = model.rows(["solve", SOLVE, "n_1_solve_method", b64(method)], *extra)
    url, scenario = make_db(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values)
    return list(run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(alt), keep_solutions=True).values())


def _costs(solves: list) -> list:
    return [pytest.approx(cost, rel=1e-6) for cost, _blocks, _rows in solves]


U = "U (fast up)"


def _only(model: Model, cls: str, name: str) -> Model:
    """The outage list has *name* alone."""
    return model.add(f"group__{cls}", ["net", name])


def _without_blocks(step) -> tuple:
    """``(what the check finds, the solution, the check, the data)`` of the solve *step*, solved without any row or block of N-1 security."""
    check, data = N1Check(step.flex_data), copy.copy(step.flex_data)
    for name, frame in check.fields(Chosen()).items():
        setattr(data, name, frame)
    first = build(data).solve(options={"mip_rel_gap": 0.0})
    return check.of(data, first, Chosen()), first, check, data


# ─── which blocks ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("listed", [False, pytest.param(True, marks=pytest.mark.release_only)])
def test_a_unit_outage(tmp_path_factory, solves, listed) -> None:
    model = _only(_town(), "unit", "U") if listed else _town()
    [step] = _run(tmp_path_factory, f"blocks_e_{listed}", model)
    assert [1000.0, 1750.0] == _costs(solves)
    assert solves[0][1:] == ([], [])
    assert solves[1][1:] == ([(U, t) for t in STEPS], [("ab", U, t) for t in STEPS])        # of three lines the one that is too weak
    assert _mw(step, "U") == dict.fromkeys(STEPS, pytest.approx(85.0, abs=1e-4)) and secure(step)
    assert [row for row in line_report(step.flex_data, step.solution, Steps(step.flex_data, None)).select("connection", "outage", "flow_after").rows() if row[0] == "ab"] == [
        ("ab", U, pytest.approx(-40.0, abs=1e-3))] * 2


def test_a_splitting_line(tmp_path_factory, solves) -> None:
    [step] = _run(tmp_path_factory, "blocks_b2", _only(_three(30.0, b=None), "connection", "ab"))
    assert [1600.0, 3600.0] == _costs(solves)
    assert solves[1][2] == [("cb", "ab (fast up)", t) for t in STEPS] and secure(step)


def test_another_deployment_than_in_proportion(tmp_path_factory, solves) -> None:
    model = _asks_for_more(85.0)
    model.values = [[*v[:3], b64(150.0)] if v[2] == "reservation" else v for v in model.values]
    [step] = _run(tmp_path_factory, "blocks_another", model)
    assert [850.0] == _costs(solves) and secure(step)
    report = line_report(step.flex_data, step.solution, Steps(step.flex_data, None)).filter(pl.col("connection") == "ab")
    assert report.select("flow_after", "overload").rows() == [(pytest.approx(-40.0, abs=1e-3), 0.0)] * 2


def test_no_deployment(tmp_path_factory, solves) -> None:
    model = _asks_for_more(100.0).unit("L", "A")
    model.values = [[*v[:3], b64(150.0)] if v[2] == "reservation" else v for v in model.values]
    [step] = _run(tmp_path_factory, "blocks_none", model)
    assert [1000.0, 1750.0] == _costs(solves) and secure(step)


@pytest.mark.parametrize("case, extra, cost, over, short", [("short", [OVERLOAD_10000], 76_000.0, None, 15.0), ("over", [], 51_000.0, 10.0, None)])
def test_what_is_paid_for_is_no_reason_to_solve_again(tmp_path_factory, solves, case, extra, cost, over, short) -> None:
    [step] = _run(tmp_path_factory, f"blocks_{case}", _town(last_resort=False), *extra)
    assert _costs(solves)[0] == 1000.0 and _costs(solves)[-1] == cost and len(solves) <= 3
    overload, uncovered = largest_overload(step.flex_data, step.solution), largest_uncovered(step.flex_data, step.solution)
    assert (overload and round(overload[0], 3)) == over and (uncovered and round(uncovered[0], 3)) == short


def test_reserve_that_no_line_joins(tmp_path_factory, solves) -> None:
    """Only a plant at W, which no line joins to the town, holds reserve: nothing can come, and no line is the reason: a block without rows.  L gives all: 6000."""
    model = Model(lines={name: (ends, {"existing": 1000.0, "post_outage_rating_ratio": 3.0}) for name, ends in (("ab", "AB"), ("ac", "AC"), ("cb", "CB"))})
    model.unit("U", "A", 100.0).unit("L", "A").reserve("U", "A", 0.0, large_failure_ratio=1.0).node("W").unit("far", "W", 100.0).reserve("far", "W", 1.0)
    model.unit("R1", "B", 5.0).reserve("R1", "B", 1.0)
    model.values = [[*v[:3], b64(1.05)] if v[2] == "post_outage_rating_ratio" else v for v in model.values]
    [step] = _run(tmp_path_factory, "blocks_nowhere", model)
    assert [1000.0, 50.0 + 95.0 * 60.0] == _costs(solves)
    assert solves[1][1] == [(U, t) for t in STEPS] and solves[1][2] == [] and secure(step)


def test_each_step_has_its_own_block(tmp_path_factory, solves) -> None:
    """60 MW in step 1 can come wherever they are held (all at B: 40 on ab), 100 in step 2 not."""
    model = _town(demand={"A": by_index("time", {"t0001": -60.0, "t0002": -100.0})})
    [step] = _run(tmp_path_factory, "blocks_step", model)
    assert [blocks for _cost, blocks, _rows in solves] == [[], [(U, "t0002")]]
    assert _mw(step, "U") == {"t0001": pytest.approx(60.0), "t0002": pytest.approx(85.0, abs=1e-4)}


def test_the_next_roll_begins_with_the_blocks_that_mattered(tmp_path_factory, solves) -> None:
    steps = _run(tmp_path_factory, "blocks_rolls", _town(), *ROLLING)
    assert [blocks for _cost, blocks, _rows in solves] == [[], [(U, "t0001")], [(U, "t0002")]]
    assert [_mw(step, "U") for step in steps] == [{t: pytest.approx(85.0, abs=1e-4)} for t in STEPS]


def test_downward_reserve(tmp_path_factory, solves) -> None:
    [step] = _run(tmp_path_factory, "blocks_down", _downward("unit"))
    assert [5700.0, 6600.0] == _costs(solves) and secure(step)


# ─── lines in whole units ──────────────────────────────────────────────────


def test_a_new_line_beside_the_splitting_one(tmp_path_factory) -> None:
    """Lines of 80 and 60 MW: 1600 and 2200 in the dispatch."""
    model = side_by_side({"80.": _beside(new(80.0, 4500.0)), "60.": _beside(new(60.0, 4500.0))})
    inv, disp = chain(tmp_path_factory, model, *(["solve", s, "n_1_solve_method", b64("violated_constraints")] for s in ("inv", "disp")))
    assert in_service(inv) == {"80.q": 1.0, "60.q": 1.0}
    assert per_hour(inv) == pytest.approx(2 * 6100.0, rel=1e-6) and per_hour(disp) == pytest.approx(1600.0 + 2200.0, rel=1e-6)
    checked(inv)
    checked(disp)


def test_a_block_has_the_rows_of_the_lines_that_may_not_be_there(tmp_path_factory, solves) -> None:
    """The reserve is behind q: U = 80 with it, 2000 + X; 6000 without."""
    models = {"built.": _behind(new(80.0, 3900.0)), "dear.": _behind(new(80.0, 4100.0)), "old.": _behind(old(80.0, 0.0))}
    [step] = _run(tmp_path_factory, "blocks_behind", side_by_side(models), *decides())
    assert in_service(step) == {"built.q": 1.0, "dear.q": 0.0, "old.q": 1.0} and per_hour(step) == pytest.approx(5900.0 + 6000.0 + 2000.0, rel=1e-6)
    d = step.flex_data
    assert d.n_1_injection_blocks.height == 3 * 2 and cstr_over(build(d), "n_1_switched_in_service_forward").height == 3 * 2
    assert secure(step)


#: ``test_a_part_that_may_be_on_either_side_leaves_nothing_unchecked`` guards the same on a pull request.
@pytest.mark.release_only
def test_a_line_in_whole_units_on_the_side_of_a_split_leaves_nothing_unchecked(tmp_path_factory, solves) -> None:
    """k and a new line q join A and B; cb, beside a new line r, brings the reserve of gC to B.  With q the outage of k does not split the network that is built, and with r on the side the factors
    of the model say nothing: the block is written with every row, and the cost is that of one solve with all of them."""
    more = {"cb": ("CB", {"existing": 30.0}), "r": ("CB", new(20.0, 10.0))}
    cost = {}
    for how in ("violated_constraints", "all_constraints"):
        model = _plant(_beside(new(40.0, 100.0), more=more, b=(100.0, None)), "gC", 100.0, 55.0, 1.0)
        [step] = _run(tmp_path_factory, f"blocks_side_{how}", model, *decides(), method=how)
        cost[how] = per_hour(step), in_service(step)
        if how == "violated_constraints":
            d = step.flex_data
            assert d.n_1_injection_blocks.height == 2 and d.n_1_injection_rows.height == N1Check(d)._injections.all.injection_rows.size
        checked(step)
    assert cost["violated_constraints"] == (pytest.approx(cost["all_constraints"][0], rel=1e-7), cost["all_constraints"][1])
    assert cost["all_constraints"][1]["q"] == 1.0


def test_a_part_that_may_be_on_either_side_leaves_nothing_unchecked(tmp_path_factory) -> None:
    """k (A-B) splits the network; D, 30 MW, needs both new lines of 20 MW to B and C, and a third could join it to A, so for the model it is on neither side: the lines to it keep their flow, d1 20 MW
    from B and d2 10 from C, which cb brings there.  gA alone, 50 MW on k, would cost 1000 + 20.  The reserve y of gC comes over cb alone, -10 + y ≤ 30: 40 on k, gB 10: 800 + 500 + 20 =
    **1320**.  In the network that is built 1/3 of y goes over D, and all 50 could come: that shows nothing of the block."""
    more = {"cb": ("CB", {"existing": 30.0}), "d3": ("AD", new(20.0, 50000.0)), **{f"d{i}": (ends, new(20.0, 10.0, post_outage_rating_ratio=3.0)) for i, ends in ((1, "BD"), (2, "CD"))}}
    cost, solved = {}, {}
    for how in ("violated_constraints", "all_constraints"):
        model = _plant(_beside(None, more=more, b=(200.0, None)), "gC", 200.0, 55.0, 1.0)
        model.values = [v for v in model.values if v[2] != "inflow"] + [["node", "B", "inflow", b64(-20.0)], ["node", "D", "inflow", b64(-30.0)]]
        [step] = _run(tmp_path_factory, f"blocks_either_{how}", model, *decides(), method=how)
        assert in_service(step) == {"d1": 1.0, "d2": 1.0, "d3": 0.0} and step.flex_data.n_1_side_open.height > 0
        cost[how], solved[how] = per_hour(step), step
    assert cost == dict.fromkeys(cost, pytest.approx(1320.0, rel=1e-6))
    found, first, check, data = _without_blocks(solved["all_constraints"])
    assert first.obj / 8760.0 == pytest.approx(1020.0, rel=1e-6)
    assert found.violated == 2 and check.fields(found.to_add)["n_1_injection_rows"].select("p", "t").rows() == [("cb", t) for t in STEPS]


# ─── numbers and the statement ─────────────────────────────────────────────


@pytest.mark.parametrize("limit, in_rounds", [(11, True), (12, False)])
def test_automatic_counts_the_rows_of_these_outages(tmp_path_factory, monkeypatch, solves, limit, in_rounds) -> None:
    """The outage list is U alone: 3 lines, 2 steps, 2 directions: 12 rows."""
    monkeypatch.setattr(_n_1_rounds, "AUTOMATIC_ROWS", limit)
    [step] = _run(tmp_path_factory, f"blocks_auto_{limit}", _only(_town(), "unit", "U"), method="automatic")
    assert len(solves) == (2 if in_rounds else 1) and (step.flex_data.n_1_injection_blocks is not None) == in_rounds


def test_a_first_guess_has_a_limit(tmp_path_factory) -> None:
    [step] = _run(tmp_path_factory, "blocks_guess", _town())
    check = N1Check(step.flex_data)
    guess = pl.DataFrame({"p": ["ac", "ab", "zz", ""], "o": [U, U, U, "gone"], "steps": [1, 2, 9, 9]})
    chosen = check.fields(check.first_guess(guess, 7))
    assert chosen["n_1_injection_rows"].select("p", "o", "t").rows() == [("ab", U, t) for t in STEPS] and chosen["n_1_injection_blocks"].height == 2
    alone = check.first_guess(pl.DataFrame({"p": [""], "o": [U], "steps": [1]}), 7)
    assert (len(alone.injection_blocks), len(alone.injection_rows), check.count(alone)) == (2, 0, 0)


def test_a_solution_without_its_block_is_not_taken_for_secure(tmp_path_factory) -> None:
    """The first solution of E, checked as one solved without any block, is broken in both steps, by 15 MW or, where more is held at B, by more;
    with the block and the row it would be the noise of the solver."""
    [step] = _run(tmp_path_factory, "blocks_first", _town(), method="all_constraints")
    found, first, check, data = _without_blocks(step)
    assert (found.violated, found.worst > 14.999, found.where, found.outage) == (2, True, "of reserve that cannot come", U)
    assert utf8(check.fields(found.to_add)["n_1_injection_rows"])["p"].to_list() == ["ab", "ab"]
    assert check.of(data, first, found.to_add).violated == 0


# ─── the most that can come ────────────────────────────────────────────────


def test_the_lines_that_keep_reserve_from_coming() -> None:
    """The town, 100 MW wanted: 85 through ab; with 200 MW on ab the 120 of the three limits of ac: 1/3 i_B + 2/3 i_C ≤ 40 with i_C ≤ 50 lets 20 + 50 through; with room on all lines nothing
    but the wish limits it."""
    per_mw = np.array([[2 / 3, 1 / 3], [1 / 3, 2 / 3]])
    held, most = np.array([[100.0] * 3, [50.0] * 3]), np.full(3, 100.0)
    forward = np.array([[40.0, 200.0, 200.0], [60.0, 40.0, 200.0]])
    deployed, limiting = most_deployed(per_mw, held, most, forward, np.full((2, 3), np.inf))
    assert deployed.sum(axis=0) == pytest.approx([85.0, 100.0, 100.0])
    assert limiting.tolist() == [[True, False, False], [False, False, False]]
    deployed, limiting = most_deployed(per_mw, held, most, np.minimum(forward, [[200.0], [30.0]]), np.full((2, 3), np.inf))
    assert deployed[:, 1] == pytest.approx([90.0, 0.0]) and limiting[:, 1].tolist() == [False, True]
