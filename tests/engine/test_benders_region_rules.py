"""Benders: each region keeps only its own rows of every FlexData field (the field rules of the region split).

Before, the split filtered a list of fields by name and gave the others whole to every region:

* a unit that no region group lists (optional per the docs) was kept in every region, so a forced flow was paid
  once per region;
* a reserve requirement made the Benders master build fail (``_reserve`` without ``group_node``), and a region
  without the reserve group's nodes would have paid its whole shortfall;
* a user constraint over flows of one region was given to the other region as ``0 >= constant`` and stopped the run.

Toy: :mod:`tests.engine._benders_two_region` (units unlisted, regions list nodes only).  Hand oracle, with
``A = hand_objective(1)`` (genB's annuity per MW, 7 642.15116) and the 48-hour operation scaled to a year
(x 8760/48 = 182.5):

* **forced** — genA has a ``fixed`` profile 0.5 on (genA, rA) and ``other_operational_cost`` 10 there: genA gives
  50 MW in all 48 hours.  Hours 1-24 rA needs 200 = 50 + 150 reverse link flow (from genB); hours 25-48 rB needs
  200 = genB + 50 forward (genA's output beyond rA's need is 50 in hours 25-48, rA has no demand then).  genB = 150
  MW.  Objective 150 A + 50 x 48 x 10 x 182.5 = 1 146 322.674 + 4 380 000 = 5 526 322.674 (the old split added
  genA's forced cost in region_B too: 9 906 322.674).
* **reserve** — reserve ``primary`` up for group res_A {rA}: ``timeseries_only``, reservation 5 MW, penalty 10 per
  MWh, provided by genA (max_share 1, reliability 1).  Holding 5 MW of genA costs 5 MW more genB (genA <= 95 in
  both halves): 5 A = 38 210.76 < the shortfall 5 x 48 x 10 x 182.5 = 438 000.  genB = 105 MW, objective 105 A =
  802 425.872.  **reserve_listing**: the same, with res_A also listing the connection ``link`` and region_B's
  unit genB (``group__connection`` / ``group__unit``): the requirement is still on rA only, in region_A only.
* **constraint** — ``genA_floor``: greater_than 5, ``period_total``, on the flow (genA, rA), genA listed in
  region_A; genA runs at 100 MW, the row does not bind: objective 100 A = 764 215.116.  (A ``period_total`` row:
  a row per time step would bind wherever the master's trade leaves rA no use for 5 MW, and the loop then needs
  more than the toy's 400 iterations.)
* **spanning_constraint** — ``gen_total``: less_than 9000 MWh over the 48 hours (``period_total``, annualised:
  9000 x 182.5), on the flows of genA (region_A) and genB (region_B).  The master holds both units whole (each
  region sees its unit's flow as a pinned import) and the constraint.  Unconstrained the units make 100 x 48 = 4800
  (genA) + 4800 (genB) MWh; with 9000 genB makes 4200, so genB = 4200 / 48 = 87.5 MW and 12.5 MW is unserved in
  every hour (600 MWh at VOLL 1000).  A MW less of genB saves A but costs 48 MWh more VOLL.  Objective 87.5 A +
  600 x 1000 x 182.5 = 668 688.227 + 109 500 000 (the old split gave each region the whole constant: its bound
  was 100 A).
* **connection_min_invest** — the link invests (genB's invest cost and lifetime) with ``invest_min_period`` 50 MW:
  the 200 MW existing already carries every trade, so the link invests the minimum, genB = 100 MW: objective
  150 A.  Its investment is the master's only (before, both regions held a copy of the minimum and region_A's
  subproblem was not optimal).

Second oracle: the monolith of the same model.  The Benders bounds must equal it (the split is exact here).
"""
from __future__ import annotations

import contextlib
import io

import pytest

import flextool.engine.solve._benders as fx_benders
from flextool.engine.solve import _region_filter
from tests.engine import _benders_two_region as two_region
from tests.engine._unit_db import b64, utf8

pytestmark = pytest.mark.solver

A = two_region.hand_objective(1.0)
YEAR = 8760 / 48
HAND = {
    "forced": 150 * A + 50 * 48 * 10 * YEAR,
    "reserve": 105 * A,
    "reserve_listing": 105 * A,
    "constraint": 100 * A,
    "spanning_constraint": 87.5 * A + 600 * 1000 * YEAR,
    "connection_min_invest": 150 * A,
}


def _case(case: str) -> tuple[list, list]:
    if case == "forced":
        ents = [["profile", "genA_fix", None], ["unit__node__profile", ["genA", "rA", "genA_fix"], None]]
        vals = [["profile", "genA_fix", "profile", b64(0.5, "float")],
                ["unit__node__profile", ["genA", "rA", "genA_fix"], "profile_method", b64("fixed", "str")],
                ["unit__outputNode", ["genA", "rA"], "other_operational_cost", b64(10.0, "float")]]
    elif case in ("reserve", "reserve_listing"):
        rug, run = ["primary", "up", "res_A"], ["primary", "up", "genA", "rA"]
        ents = [["group", "res_A", None], ["group__node", ["res_A", "rA"], None],
                ["reserve__upDown__group", rug, None], ["reserve__upDown__unit__node", run, None]]
        vals = [["reserve__upDown__group", rug, "reserve_method", b64("timeseries_only", "str")],
                ["reserve__upDown__group", rug, "reservation", b64(5.0, "float")],
                ["reserve__upDown__group", rug, "penalty_reserve", b64(10.0, "float")],
                ["reserve__upDown__unit__node", run, "max_share", b64(1.0, "float")],
                ["reserve__upDown__unit__node", run, "reliability", b64(1.0, "float")]]
        if case == "reserve_listing":
            ents += [["group__connection", ["res_A", "link"], None], ["group__unit", ["res_A", "genB"], None]]
    elif case == "spanning_constraint":
        coeff = b64({"type": "map", "index_type": "str", "index_name": "constraint", "data": [["gen_total", 1.0]]},
                    "map")
        ents = [["constraint", "gen_total", None]]
        vals = [["constraint", "gen_total", "sense", b64("less_than", "str")],
                ["constraint", "gen_total", "constant", b64(9000 * YEAR, "float")],
                ["constraint", "gen_total", "constraint_period_method", b64("period_total", "str")],
                ["unit__outputNode", ["genA", "rA"], "constraint_flow_coeff", coeff],
                ["unit__outputNode", ["genB", "rB"], "constraint_flow_coeff", coeff]]
    elif case == "connection_min_invest":
        ents = []
        vals = [["connection", "link", "invest_method", b64("invest_period", "str")],
                ["connection", "link", "invest_cost", b64(two_region.INVEST_COST, "float")],
                ["connection", "link", "lifetime_technical", b64(two_region.LIFETIME, "float")],
                ["connection", "link", "lifetime_method", b64("reinvest_automatic", "str")]]
        vals += [["connection", "link", f"invest_{side}_period",
                  b64({"index_type": "str", "index_name": "period", "data": [["p2020", value]]}, "map")]
                 for side, value in (("min", 50.0), ("max", 1000.0))]
    else:
        coeff = b64({"type": "map", "index_type": "str", "index_name": "constraint", "data": [["genA_floor", 1.0]]},
                    "map")
        ents = [["constraint", "genA_floor", None], ["group__unit", ["region_A", "genA"], None]]
        vals = [["constraint", "genA_floor", "sense", b64("greater_than", "str")],
                ["constraint", "genA_floor", "constant", b64(5.0, "float")],
                ["constraint", "genA_floor", "constraint_period_method", b64("period_total", "str")],
                ["unit__outputNode", ["genA", "rA"], "constraint_flow_coeff", coeff]]
    return ents, vals


def _run(tmp_path_factory, case: str, decomposition: str):
    from flextool.engine import run_chain_from_db

    ents, vals = _case(case)
    url, scen = two_region.build(tmp_path_factory, transfer_method="regular", decomposition=decomposition,
                                 alt=f"rules_{case}_{decomposition}", extra_entities=ents, extra_values=vals)
    got: dict = {}
    real_solve, real_split = fx_benders.solve_benders, _region_filter.split

    def _solve(*args, **kwargs):
        got["result"] = real_solve(*args, **kwargs)
        return got["result"]

    def _split(*args, **kwargs):
        got["splits"] = real_split(*args, **kwargs)
        return got["splits"]

    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(io.StringIO()):
        mp.setattr(fx_benders, "solve_benders", _solve)
        mp.setattr(_region_filter, "split", _split)
        steps = run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"rules_{case}_{decomposition}"),
                                  keep_solutions=True)
    return steps[two_region.SOLVE], got


class _Runs:
    """The runs of the module, each made on first use (a failing case fails its own tests only)."""

    def __init__(self, tmp_path_factory):
        self._factory, self._done = tmp_path_factory, {}

    def __getitem__(self, key: tuple[str, str]):
        if key not in self._done:
            self._done[key] = _run(self._factory, *key)
        return self._done[key]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return _Runs(tmp_path_factory)


@pytest.mark.parametrize("case", list(HAND))
def test_benders_bounds_are_the_hand_value_and_the_monolith(runs, case):
    step, got = runs[(case, "benders")]
    mono = runs[(case, "none")][0]
    assert mono.optimal and not mono.is_benders
    assert float(mono.obj) == pytest.approx(HAND[case], rel=1e-6)
    assert step.is_benders and step.optimal, (step.benders_gap, step.benders_iterations)
    result = got["result"]
    assert result.lower_bound == pytest.approx(HAND[case], rel=1e-6)
    assert result.upper_bound == pytest.approx(HAND[case], rel=1e-6)
    assert float(step.solution.obj) == pytest.approx(HAND[case], rel=1e-6)


def _names(frame, col: str) -> set[str]:
    if frame is None:
        return set()
    frame = frame.frame if hasattr(frame, "frame") else frame
    return set(utf8(frame.select(col))[col].to_list()) if frame.height else set()


def test_unlisted_unit_is_only_in_the_region_of_its_node(runs):
    splits = {s.region: s.data for s in runs[("forced", "benders")][1]["splits"]}
    assert "genA" in _names(splits["region_A"].process_source_sink, "p")
    assert "genA" in _names(splits["region_A"].process_profile_fixed, "p")
    for field in ("process_source_sink", "process_profile_fixed", "p_unitsize", "process_unit"):
        assert "genA" not in _names(getattr(splits["region_B"], field), "p"), field
    assert "genB" not in _names(splits["region_A"].process_source_sink, "p")


@pytest.mark.parametrize("case", ["reserve", "reserve_listing"])
def test_reserve_requirement_is_only_in_the_region_of_its_group(runs, case):
    splits = {s.region: s.data for s in runs[(case, "benders")][1]["splits"]}
    assert _names(splits["region_A"].reserve_upDown_group, "g") == {"res_A"}
    assert _names(splits["region_A"].process_reserve_upDown_node_active, "p") == {"genA"}
    for field in ("reserve_upDown_group", "pdtReserve_upDown_group_reservation", "process_reserve_upDown_node_active",
                  "p_reserve_upDown_group_penalty_reserve"):
        assert not _names(getattr(splits["region_B"], field), "g" if "group" in field else "p"), field


def test_constraint_is_only_in_the_region_of_its_terms(runs):
    splits = {s.region: s.data for s in runs[("constraint", "benders")][1]["splits"]}
    # tests.json's other constraints have no term in this solve: every region keeps them, as the whole model does.
    assert "genA_floor" in _names(splits["region_A"].p_constraint_constant, "cn")
    assert _names(splits["region_A"].flow_constraint_idx, "cn") == {"genA_floor"}
    for field in ("p_constraint_constant", "constraint_period_total", "flow_constraint_idx"):
        assert "genA_floor" not in _names(getattr(splits["region_B"], field), "cn"), field


def test_cut_connection_investment_is_only_in_the_master(runs):
    splits = runs[("connection_min_invest", "benders")][1]["splits"]
    for s in splits:
        for field in ("pd_invest_set", "ed_invest_set", "ed_invest_min_period", "ed_lifetime_fixed_cost"):
            assert "link" not in _names(getattr(s.data, field), "p" if field.startswith("pd") else "e"), field


def test_spanning_constraint_lives_in_the_master(runs):
    splits = runs[("spanning_constraint", "benders")][1]["splits"]
    for s in splits:
        for field in ("p_constraint_constant", "constraint_period_total", "flow_constraint_idx"):
            assert "gen_total" not in _names(getattr(s.data, field), "cn"), (s.region, field)
        unit = {"region_A": "genA", "region_B": "genB"}[s.region]
        assert unit not in _names(s.data.process_source_sink, "p")
        assert [(h.original_p, h.side) for h in s.half_flows if h.original_p == unit] == [(unit, "import")]


def test_co2_cap_over_two_regions_is_refused_before_any_solve(tmp_path_factory):
    """V11's CO2 case on the toy: one cap over the fuel of genA (region_A) and genB (region_B) from a commodity node
    of no region.  Each region would have emitted up to the whole cap."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.input._solve_state import FlexToolConfigError

    ents = [["commodity", "coal", None], ["node", "fuel", None], ["commodity__node", ["coal", "fuel"], None],
            ["unit__inputNode", ["genA", "fuel"], None], ["unit__inputNode", ["genB", "fuel"], None],
            ["group", "co2_cap", None], ["group__node", ["co2_cap", "fuel"], None]]
    vals = [["node", "fuel", "node_type", b64("commodity", "str")],
            ["commodity", "coal", "co2_content", b64(0.3, "float")],
            ["group", "co2_cap", "co2_method", b64("period", "str")],
            ["group", "co2_cap", "co2_max_period", b64(1000.0, "float")]]
    url, scen = two_region.build(tmp_path_factory, transfer_method="regular", alt="rules_co2_span",
                                 extra_entities=ents, extra_values=vals)
    calls = []
    real_solve = fx_benders.solve_benders
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(io.StringIO()):
        mp.setattr(fx_benders, "solve_benders", lambda *a, **k: calls.append(1) or real_solve(*a, **k))
        with pytest.raises(FlexToolConfigError, match=r"CO2 cap group 'co2_cap' caps flows of processes in regions "
                                                      r"region_A, region_B \(region_A: genA; region_B: genB\)"):
            run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("rules_co2_span"))
    assert calls == [1]
