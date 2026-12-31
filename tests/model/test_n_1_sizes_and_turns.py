"""N-1 security with plants of very unlike sizes and with many plants at one node (``engine/model/_n_1_flows.py``, ``_n_1_check.py``).

Hand values, CUR per hour; the town is that of ``test_n_1_injection``: a triangle A, B, C with a demand of 100 MW at A, U at A 10 CUR/MWh, L there 60 and without reserve, R1 (100 MW) at B
and R2 (50 MW) at C with the reserve.  Of an import i_B and i_C 2/3 i_B + 1/3 i_C is on ab.

* **Beside a plant of any size**: V (C, 9000 CUR/MWh) may fail too, and stands still.  With s MW too little on ab U = 100 − s: 1000 + **50 s**.  s is far below 1e-6 of what V could lose, and
  is found all the same: the limit of what counts is a share of what the outage itself needs.  ab: 2/3 (50 − s) + 50/3.  *A small town*, 0.1 MW, all of the reserve at C: ab = (0.1 − s) / 3, s = 0.0009:
  1 + 0.045 = **1.045**.  *U at A 0.6 and B 0.4* (``test_n_1_split_unit``): 5 MW from L: **1450**.
* **Plants that take turns**: U0, U1, … at A cost 10, 10.1, …, and ab and ac have 1 MW: 2 MW can come after an outage.  So each of twelve gives 2: 24 MW cost 2 · (120 + 6.6) = 253.2, L 76 MW:
  **4813.2**.  Solved with the outages that matter the first solution has U0 alone; with its block U1 takes its place, and then all of them have theirs: three solves.
* **At nodes of their own**: the same twelve, each behind a line of 1000 MW to A: from the solve on that adds every violated row all outages of the network have their blocks.
* **Lines in whole units without a block of reserve**: A-B with two lines of 100 MW and a new one q of 100 for 1000; gA 20 CUR/MWh at A, P 50 at B, which holds the reserve, a demand of 180 at B.
  The outage of a line leaves 100 MW: 80 from P cost 2400 more than q: 3600 + 1000 = **4600**.  With gA at A 0.5 and B 0.5 and a demand of 300: 150 come over the lines: 6000 + 1000 = **7000**."""
from __future__ import annotations

import numpy as np
import pytest

from flextool.engine.model import _n_1_deployment
from flextool.engine.model._n_1_deployment import most_deployed
from flextool.engine.model._n_1_flows import Steps, uncovered_losses
from flextool.engine.output._reserve_report import reserve_requirement_report
from flextool.engine.solve._orchestration import _n_1_rounds
from tests.engine._unit_db import b64
from tests.model._n_1_db import STEPS, with_methods
from tests.model.test_lines_in_service_reserve import checked, decides, in_service, new, per_hour, secure
from tests.model.test_n_1_injection import Model, _town, _with_providers
from tests.model.test_n_1_injection_rounds import _run, _without_blocks, solves  # noqa: F401
from tests.model.test_n_1_split_unit import _fails, _plant

pytestmark = pytest.mark.solver


def _costing(model: Model, name: str, node: str, cost: float) -> Model:
    model.values.append(["unit__outputNode", [name, node], "other_operational_cost", b64(cost)])
    return model


# ─── beside a plant of any size ────────────────────────────────────────────


def _beside_v(size: float, s: float) -> Model:
    return _costing(_town(ab=2 / 3 * (50.0 - s) + 50.0 / 3).unit("V", "C", size).reserve("V", "C", 0.0, large_failure_ratio=1.0), "V", "C", 9000.0)


def _small(s: float) -> Model:
    model = Model(ab=(0.1 - s) / 3, demand={"A": 0.1}).unit("U", "A", 0.1).reserve("U", "A", 0.0, large_failure_ratio=1.0)
    return model.unit("L", "A").unit("R2", "C", 50.0).reserve("R2", "C", 1.0)


def _split_beside_v() -> Model:
    return _plant(_fails("reduced", 50.0), "V", {"C": {}}, 9000.0, 1e7, ratio=1.0)


LARGE = {"1e5": (_beside_v(1e5, 0.09), 1000.0, 1004.5, 0.09), "1e7": (_beside_v(1e7, 9.0), 1000.0, 1450.0, 9.0), "small": (_small(0.0009), 1.0, 1.045, 0.0009), "split": (_split_beside_v(), 1000.0, 1450.0, 10.0 / 3)}


CASES = pytest.mark.parametrize("case", [case if case in ("1e7", "small") else pytest.param(case, marks=pytest.mark.release_only) for case in LARGE])


@CASES
def test_what_counts_goes_by_the_need_of_the_outage(tmp_path_factory, solves, case) -> None:  # noqa: F811
    model, first, cost, _short = LARGE[case]
    for method in ("all_constraints", "violated_constraints"):
        solves.clear()
        [step] = _run(tmp_path_factory, f"large_{case}_{method[:3]}", model, method=method)
        assert per_hour(step) == pytest.approx(cost, rel=1e-6), method
        assert secure(step)
        checked(step)
    assert [found[0] for found in solves] == pytest.approx([first, cost], rel=1e-6)


@CASES
def test_the_results_say_what_is_missing(tmp_path_factory, case) -> None:
    """The solution without a block of the reserve, of which at least *short* MW cannot come (more where the solver holds more of it at B): in the check, in the statement and the tables, and
    in the check of the run log."""
    model, _first, _cost, short = LARGE[case]
    [step] = _run(tmp_path_factory, f"said_{case}", model, method="all_constraints")
    found, first, _check, data = _without_blocks(step)
    assert (found.violated, found.outage) == (2, "U (fast up)")
    missing = uncovered_losses(data, first, Steps(data, None)).sort("t")
    assert set(missing["o"]) == {"U (fast up)"} and missing["uncovered"].max() == pytest.approx(found.worst, rel=1e-3) and missing["uncovered"].min() > short * 0.999
    _summary, _provider, violations = reserve_requirement_report(data, first)
    assert violations["shortfall"].to_list() == [0.0] * 2 and violations.sort("time")["deficit"].to_list() == pytest.approx(missing["uncovered"].to_list(), rel=1e-6)


# ─── plants that take turns ────────────────────────────────────────────────


def _many(places: list, n: int = 12) -> Model:
    """U0 … at A (``None``), at a node of its own (a name), or split over A and C."""
    model = _with_providers(Model(ab=1.0, ac=1.0, cb=50.0)).unit("L", "A")
    for i, place in enumerate(places * (n // len(places))):
        name, node = f"U{i:02d}", "A"
        if place == "own":
            node = f"N{i:02d}"
            model.node(node, network=True).link(f"to_{node}", "A", node, existing=1000.0, reactance=0.1)
        at = {node: {}} if place != "split" else {"A": {"fixed_flow_share": 0.5}, "C": {"fixed_flow_share": 0.5}}
        _plant(model, name, at, 10.0 + 0.1 * i, 100.0, ratio=1.0, listed=False)
    return model


@pytest.mark.nightly_heavy
def test_plants_at_one_node(tmp_path_factory, solves) -> None:  # noqa: F811
    [step] = _run(tmp_path_factory, "turns_one", _many([None]))
    assert per_hour(step) == pytest.approx(4813.2, rel=1e-6) and secure(step)
    assert [len(blocks) for _cost, blocks, _rows in solves] == [0, 2, 24]
    assert {p for p, _o, _t in solves[-1][2]} <= {"ab", "ac"}


def test_a_plant_that_is_not_available_gets_no_block(tmp_path_factory, solves) -> None:  # noqa: F811
    """U11 has no availability: 2 MW less of it: 2 · (110 + 5.5) + 78 · 60 = 4911."""
    model = _many([None])
    model.values.append(["unit", "U11", "availability", b64(0.0)])
    [step] = _run(tmp_path_factory, "turns_available", model)
    assert per_hour(step) == pytest.approx(4911.0, rel=1e-6) and secure(step)
    assert [len(blocks) for _cost, blocks, _rows in solves] == [0, 2, 22]


def test_split_plants_beside_others(tmp_path_factory, solves) -> None:  # noqa: F811
    cost = {}
    for method in ("all_constraints", "violated_constraints"):
        solves.clear()
        [step] = _run(tmp_path_factory, f"turns_split_{method[:3]}", _many([None, "split"]), method=method)
        cost[method] = per_hour(step)
        assert secure(step)
    assert cost["violated_constraints"] == pytest.approx(cost["all_constraints"], rel=1e-7)
    assert len(solves) <= 6


def test_plants_at_nodes_of_their_own(tmp_path_factory, solves, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(_n_1_rounds, "ADD_EVERY_FROM", 3)
    [step] = _run(tmp_path_factory, "turns_own", _many(["own"]))
    assert per_hour(step) == pytest.approx(4813.2, rel=1e-6) and secure(step)
    assert len(solves) == 4 and len(solves[-1][1]) == 24


# ─── lines in whole units ──────────────────────────────────────────────────


@with_methods("split, demand, cost", {"split": (True, 300.0, 7000.0), "whole": (False, 180.0, 4600.0)}, both=0, most=1)
def test_a_row_of_a_line_before_any_block_of_reserve(tmp_path_factory, split, demand, cost, rounds) -> None:
    model = Model(lines={"l1": ("AB", {"existing": 100.0}), "l2": ("AB", {"existing": 100.0}), "q": ("AB", new(100.0, 1000.0))}, demand={"B": demand})
    _plant(model, "gA", {"A": {"fixed_flow_share": 0.5}, "B": {"fixed_flow_share": 0.5}} if split else {"A": {}}, 20.0, 400.0, ratio=1.0, listed=False)
    _plant(model, "P", {"B": {}}, 50.0, 400.0, held=1.0)
    [step] = _run(tmp_path_factory, f"no_block_{split}_{rounds[:3]}", model, *decides(), method=rounds)
    assert per_hour(step) == pytest.approx(cost, rel=1e-6) and in_service(step) == {"q": 1.0}
    assert secure(step)


# ─── the most that can come, in small numbers ──────────────────────────────


@pytest.mark.parametrize("scale", [1e-6, 1e-4, 1e-2, 1e5])
def test_the_most_that_can_come_does_not_go_by_the_size(scale) -> None:
    """The same network with every MW times *scale*: what comes is that times as much, and within the limits.  The town, 100 · scale MW wanted: 85 through ab; from a wish of 50 on what is
    wanted comes; and eight nodes behind twelve lines, 50 times."""
    per_mw, held = np.array([[2 / 3, 1 / 3], [1 / 3, 2 / 3]]), np.array([[100.0] * 3, [50.0] * 3])
    deployed, limiting = most_deployed(per_mw, held * scale, np.array([100.0, 50.0, 0.0]) * scale, np.array([[40.0] * 3, [60.0] * 3]) * scale, np.full((2, 3), np.inf))
    assert deployed.sum(axis=0) / scale == pytest.approx([85.0, 50.0, 0.0], rel=1e-6)
    assert limiting.tolist() == [[True, False, False], [False, False, False]]
    rng = np.random.default_rng(1)
    for _case in range(50):
        per_mw, held = rng.uniform(-1.0, 1.0, (12, 8)), rng.uniform(0.0, 1.0, (8, 5))
        most, forward, back = held.sum(axis=0) * rng.uniform(0.3, 1.2, 5), rng.uniform(0.0, 0.5, (12, 5)), rng.uniform(0.0, 0.5, (12, 5))
        whole = most_deployed(per_mw, held, most, forward, back)[0]
        found = most_deployed(per_mw, held * scale, most * scale, forward * scale, back * scale)[0] / scale
        assert found.sum(axis=0) == pytest.approx(whole.sum(axis=0), rel=1e-6)
        assert (per_mw @ found <= forward + 1e-6).all() and (-per_mw @ found <= back + 1e-6).all()


@pytest.mark.parametrize("together_only", [True, False])
def test_a_solver_that_fails_shows_nothing_more_than_the_lines_carry(monkeypatch, together_only) -> None:
    """In proportion 2/3 and 1/3 of what comes: 5/9 of it on ab: 72 MW.  Steps that fail together are solved one by one."""
    real = _n_1_deployment._solve
    monkeypatch.setattr(_n_1_deployment, "_solve", lambda per_mw, held, *room: None if not together_only or held.shape[1] > 1 else real(per_mw, held, *room))
    per_mw, held = np.array([[2 / 3, 1 / 3], [1 / 3, 2 / 3]]), np.array([[100.0] * 2, [50.0] * 2])
    deployed, limiting = most_deployed(per_mw, held, np.full(2, 100.0), np.array([[40.0] * 2, [60.0] * 2]), np.full((2, 2), np.inf))
    assert deployed.sum(axis=0) == pytest.approx([85.0 if together_only else 72.0] * 2)
    assert limiting[0].all() and (per_mw @ deployed)[0] == pytest.approx([40.0] * 2)


def test_a_block_is_written_where_the_solver_fails(tmp_path_factory, solves, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(_n_1_deployment, "_solve", lambda *problem: None)
    [step] = _run(tmp_path_factory, "failed_lp", _town())
    assert [found[0] for found in solves] == pytest.approx([1000.0, 1750.0], rel=1e-6) and [blocks for _cost, blocks, _rows in solves] == [[], [("U (fast up)", t) for t in STEPS]]
